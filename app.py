"""App demo: ảnh bìa sách -> OCR (docTR) -> từ khóa (underthesea) -> tìm sách & Google Books.
Giao diện (Duy) nối với backend book_cover_ocr (Kiệt).

Cài trên Colab:
  !pip install -q gradio "python-doctr[torch]" opencv-python-headless numpy underthesea rapidfuzz pillow requests
Chạy:  !python app.py   (để cùng thư mục với book_cover_ocr.py và book_lookup.py)
Dữ liệu sách riêng: đặt books.json (danh sách dict giống SAMPLE_BOOKS) cùng thư mục.
"""
import html
import importlib.util
import os
import time
import traceback

from urllib.parse import quote_plus

import gradio as gr

try:
    import book_cover_ocr as bco
except ImportError:
    import book_cover_ocr_kiet as bco

try:
    from book_lookup import (
        build_query,
        build_query_candidates,
        google_books_search_url,
        search_online_books,
    )
except ImportError:
    search_online_books = None
    build_query_candidates = None
    google_books_search_url = None

BOOKS_FILE = os.environ.get("BOOKS_JSON", "books.json")


def load_all_books():
    """Gộp 12 sách mẫu + books.json, bỏ sách trùng tên."""
    books = bco.load_books()
    if os.path.exists(BOOKS_FILE):
        seen = {bco.normalize(b.get("title", "")) for b in books}
        for b in bco.load_books(BOOKS_FILE):
            key = bco.normalize(b.get("title", ""))
            if key and key not in seen:
                books.append(b)
                seen.add(key)
    return books


BOOKS = load_all_books()
esc = html.escape


def _fallback_google_books_url(title, author=""):
    if google_books_search_url is not None:
        return google_books_search_url(title, author)
    q = " ".join(part.strip() for part in (title, author) if part and part.strip())
    return f"https://books.google.com/books?q={quote_plus(q)}" if q else "https://books.google.com/"


def online_fallback(text, min_score=45, from_ocr=True, keywords=None, ocr_text=""):
    """Tra Google Books (Open Library dự phòng), giữ link + ảnh bìa để hiển thị kết quả gần nhất."""
    if search_online_books is None:
        return []
    if from_ocr:
        queries = (
            build_query_candidates(text, keywords=keywords)
            if build_query_candidates is not None
            else [build_query(text)]
        )
        query = queries[0] if queries else ""
        extra_queries = queries[1:]
    else:
        query = text.strip()
        extra_queries = None
    if not query:
        return []
    try:
        found = search_online_books(
            query,
            max_results=3,
            min_score=min(min_score, 45),
            ocr_text=ocr_text or (text if from_ocr else ""),
            queries=extra_queries,
        )
    except Exception:
        traceback.print_exc()
        return []
    items = []
    for b in found:
        raw_desc = b.get("description") or ""
        source = b.get("source", "Google Books")
        desc = f"{raw_desc} (Nguồn: {source})" if raw_desc else f"Kết quả tra cứu gần nhất từ {source}."
        items.append({
            "book": {
                "title": b["title"],
                "subtitle": "",
                "author": b.get("author") or "(không rõ)",
                "category": b.get("category", ""),
                "publisher": b.get("publisher", ""),
                "year": b.get("year", ""),
                "isbn": b.get("isbn", ""),
                "description": desc,
                "link": b.get("link") or _fallback_google_books_url(b["title"], b.get("author", "")),
                "thumbnail": b.get("thumbnail", ""),
                "source": source,
            },
            "score": min(b["score"], 89.0),  # tối đa 89% để app hiện "có thể là", không khẳng định
            "matched_keywords": [],
        })
    return items


# ---------------- Kiểm tra môi trường ----------------
def check_env():
    warns = []
    if importlib.util.find_spec("doctr") is None:
        warns.append('Chưa cài docTR. Chạy: pip install "python-doctr[torch]"')
    if importlib.util.find_spec("torch") is None:
        warns.append('Chưa cài PyTorch cho docTR. Chạy: pip install torch torchvision')
    return warns


ENV_WARNINGS = check_env()
try:  # nạp sẵn underthesea để lần quét đầu không bị chậm
    bco.extract_keywords("khởi động", k=1)
except Exception as e:
    ENV_WARNINGS.append(f"underthesea chưa dùng được: {e}")

# ---------------- Xử lý: làm sạch từ khóa, tìm sách ----------------
# Những từ hay in trên bìa nhưng không nói gì về tên sách (so khớp không dấu)
STOP = set("""ban dich duoc doc viet nam yeu thich hien nay nxb nha xuat tai lan thu new edition
bestseller best seller first news international tac gia tong hop tp hcm hn cuon sach hay nhat moi
thoi dai dua den thanh cong""".split())


def clean_keywords(cands, limit=12):
    """Bỏ từ khóa quá ngắn, toàn từ in trên bìa, hoặc nằm trọn trong cụm dài hơn."""
    out = []
    for c in cands:
        n = bco.normalize(c)
        toks = [bco.strip_accents(t) for t in n.split()]
        if not toks or all(t in STOP for t in toks):
            continue
        if sum(len(t) for t in toks) < 4 or (len(toks) == 1 and toks[0].isdigit()):
            continue
        if n not in out:
            out.append(n)
    out = [p for p in out if not any(p != q and f" {p} " in f" {q} " for q in out)]
    return out[:limit]


def plain(s):
    return bco.strip_accents(bco.normalize(s or ""))


def really_on_cover(book, text):
    """Chỉ nhận sách nếu tên sách hoặc tên tác giả thực sự xuất hiện trong chữ OCR."""
    words = plain(text).split()
    title = plain(book.get("title", "").split(":")[0]).split()
    author = " ".join(plain(book.get("author", "")).split())
    title_hit = bool(title) and sum(w in words for w in title) / len(title) >= 0.6
    author_hit = len(author.split()) >= 2 and f" {author} " in f" {' '.join(words)} "
    return "title" if title_hit else "author" if author_hit else None


def search_pass(text, min_score):
    """Từ khóa = cụm danh từ (underthesea) + từng dòng chữ trên bìa (thường là tên sách/tác giả)."""
    nouns = bco.extract_keywords(text, k=12)
    lines = [l for l in text.splitlines() if 2 <= len(l.split()) <= 7]
    kws = clean_keywords(nouns + lines)
    res = bco.search_books(kws, raw_text=text, books=BOOKS, top_k=20, min_score=min_score)
    kept = []
    for r in res:
        hit = really_on_cover(r["book"], text)
        if hit == "author":  # cùng tác giả chưa chắc cùng cuốn -> hạ điểm để còn tra online
            note = "Chỉ khớp tên tác giả, có thể là cuốn khác của cùng tác giả."
            r = {**r, "score": min(r["score"], 70.0), "book": {**r["book"], "description": note}}
        if hit:
            kept.append(r)
    kept.sort(key=lambda r: r["score"], reverse=True)
    return kws, kept[:5]


def merge_lines(a, b):
    seen = {bco.normalize(l) for l in a.splitlines()}
    extra = [l for l in b.splitlines() if bco.normalize(l) not in seen]
    return "\n".join(a.splitlines() + extra)


def ocr_boost(img):
    """OCR bổ sung bằng docTR với ảnh tăng tương phản (LAB CLAHE) khi lần đọc đầu chưa rõ."""
    return bco.extract_text_with_confidence(img, smart_retry=True, enhance=True)


def recognize(img, fast, min_score):
    t0 = time.perf_counter()
    r1 = bco.extract_text_with_confidence(img, smart_retry=not fast)
    text, conf = r1["text"], r1["confidence"]
    t_ocr = time.perf_counter() - t0
    if fast and not text.strip():
        return None
    t1 = time.perf_counter()
    kws, res = search_pass(text, min_score)
    # Chưa chắc chắn -> docTR tăng tương phản, gộp dòng chữ rồi tìm lại
    if not fast and (not res or res[0]["score"] < 90):
        t2 = time.perf_counter()
        r2 = ocr_boost(img)
        t_ocr += time.perf_counter() - t2
        if r2["text"].strip():
            text = merge_lines(text, r2["text"])
            conf = max(conf, r2["confidence"])
            kws, res = search_pass(text, min_score)
    if not text.strip():
        return None
    if res:  # giữ kết quả phụ chỉ khi gần với kết quả đầu và có từ khóa khớp thật
        top = res[0]["score"]
        res = [res[0]] + [r for r in res[1:] if r["score"] >= max(min_score, top - 15) and r["matched_keywords"]]
    if not res or res[0]["score"] < 80:  # không có hoặc chưa chắc chắn -> tra Google Books
        online = online_fallback(text, min_score=min_score, from_ocr=True, keywords=kws, ocr_text=text)
        seen = {bco.normalize(x["book"]["title"]) for x in res}
        res = res + [x for x in online if bco.normalize(x["book"]["title"]) not in seen]
        res.sort(key=lambda x: x["score"], reverse=True)
    return {"text": text, "conf": conf, "keywords": kws, "results": res[:3],
            "t_ocr": t_ocr, "t_search": time.perf_counter() - t1}


# ---------------- Giao diện ----------------
CSS = """
<style>
#scan-btn{font-size:18px!important;font-weight:700!important;padding:14px 0!important}
.bk-card{border:1px solid rgba(128,128,128,.35);border-radius:16px;padding:16px 20px;margin-bottom:12px;line-height:1.5}
.bk-card.top{border:2px solid rgba(99,102,241,.7);padding:20px 24px}
.bk-row{display:flex;gap:16px;align-items:flex-start}
.bk-thumb{width:84px;min-width:84px;border-radius:8px;border:1px solid rgba(128,128,128,.25);object-fit:cover}
.bk-main{flex:1;min-width:0}
.bk-label{font-size:12px;letter-spacing:.08em;text-transform:uppercase;opacity:.65;margin:12px 0 6px}
.bk-title{font-size:22px;font-weight:700;margin:2px 0}
.bk-card.top .bk-title{font-size:26px}
.bk-sub{opacity:.7;font-size:14px}
.bk-meta{font-size:14px;opacity:.85;margin-top:6px}
.bk-chip{display:inline-block;padding:3px 11px;margin:3px 6px 3px 0;border-radius:999px;font-size:13px;
 background:rgba(99,102,241,.15);border:1px solid rgba(99,102,241,.4)}
.bk-chip.g{background:rgba(16,185,129,.18);border-color:rgba(16,185,129,.5)}
.bk-score{float:right;font-weight:700;font-size:14px;padding:3px 12px;border-radius:999px;background:rgba(16,185,129,.2);border:1px solid rgba(16,185,129,.5)}
.bk-score.mid{background:rgba(245,158,11,.2);border-color:rgba(245,158,11,.55)}
.bk-score.low{background:rgba(239,68,68,.15);border-color:rgba(239,68,68,.5)}
.bk-bar{height:6px;border-radius:99px;background:rgba(128,128,128,.25);margin:10px 0 2px;overflow:hidden}
.bk-bar>div{height:100%;background:rgba(16,185,129,.85)}
.bk-bar.mid>div{background:rgba(245,158,11,.9)}.bk-bar.low>div{background:rgba(239,68,68,.85)}
.bk-actions{margin-top:12px;display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.bk-link{display:inline-block;padding:6px 14px;border-radius:10px;font-size:13px;font-weight:600;text-decoration:none!important;
 background:rgba(59,130,246,.16);border:1px solid rgba(59,130,246,.5);color:inherit!important}
.bk-link:hover{background:rgba(59,130,246,.28)}
.bk-source{font-size:12px;opacity:.7;padding:4px 10px;border-radius:999px;border:1px solid rgba(128,128,128,.35)}
.bk-banner{border-radius:12px;padding:12px 16px;margin-bottom:12px;font-size:16px;font-weight:600;
 background:rgba(16,185,129,.15);border:1px solid rgba(16,185,129,.5)}
.bk-banner.mid{background:rgba(245,158,11,.15);border-color:rgba(245,158,11,.55)}
.bk-banner.low{background:rgba(239,68,68,.12);border-color:rgba(239,68,68,.5)}
.bk-foot{font-size:12px;opacity:.6;margin-top:6px}
.bk-empty{border:2px dashed rgba(128,128,128,.4);border-radius:16px;padding:44px 24px;text-align:center;opacity:.7}
.bk-warn{border:1px solid rgba(245,158,11,.55);background:rgba(245,158,11,.1);border-radius:12px;padding:10px 16px;margin-bottom:10px;font-size:14px}
</style>
"""
HEADER = CSS + """
<div style="text-align:center;margin:8px 0 14px">
 <div style="font-size:30px;font-weight:800">📚 Nhận diện sách từ ảnh bìa</div>
 <div style="opacity:.7">Ảnh bìa → OCR docTR → từ khóa underthesea → tìm trong CSDL &amp; Google Books</div>
</div>""" + "".join(f'<div class="bk-warn">⚠️ {esc(w)}</div>' for w in ENV_WARNINGS)
EMPTY = '<div class="bk-empty">📷<br>Tải ảnh bìa sách lên, rồi bấm <b>Quét bìa sách</b>.</div>'
LOADING = '<div class="bk-empty">⏳ Đang đọc chữ trên bìa và tìm sách…</div>'


def chips(items, cls=""):
    if not items:
        return '<span style="opacity:.6">(không có)</span>'
    return "".join(f'<span class="bk-chip {cls}">{esc(str(i))}</span>' for i in items)


def banner(text, cls=""):
    return f'<div class="bk-banner {cls}">{text}</div>'


def level(score):
    return "" if score >= 90 else "mid" if score >= 75 else "low"


def _safe_http_url(url):
    u = str(url or "").strip()
    return u if u.startswith(("https://", "http://")) else ""


def book_card(item, top=False):
    b, score = item["book"], item["score"]
    lv = level(score)
    meta = " · ".join(esc(str(b[k])) for k in ("category", "publisher", "year") if b.get(k))
    sub = f'<div class="bk-sub">{esc(b["subtitle"])}</div>' if b.get("subtitle") else ""
    isbn = f' · ISBN {esc(str(b["isbn"]))}' if b.get("isbn") else ""
    desc = f'<div class="bk-meta">{esc(b["description"])}</div>' if b.get("description") else ""
    matched = item.get("matched_keywords") or []

    source = b.get("source") or "CSDL nội bộ"
    direct_link = _safe_http_url(b.get("link"))
    gb_search_url = _fallback_google_books_url(b.get("title", ""), b.get("author", ""))

    action_links = []
    if direct_link and "books.google" in direct_link:
        action_links.append(
            f'<a class="bk-link" href="{esc(direct_link, quote=True)}" target="_blank" rel="noopener noreferrer">📖 Xem trên Google Books ↗</a>'
        )
    else:
        action_links.append(
            f'<a class="bk-link" href="{esc(gb_search_url, quote=True)}" target="_blank" rel="noopener noreferrer">🔎 Xem trên Google Books ↗</a>'
        )
        if direct_link:
            action_links.append(
                f'<a class="bk-link" href="{esc(direct_link, quote=True)}" target="_blank" rel="noopener noreferrer">📖 Nguồn {esc(source)} ↗</a>'
            )

    thumb_url = _safe_http_url(b.get("thumbnail"))
    thumb_html = (
        f'<img class="bk-thumb" src="{esc(thumb_url, quote=True)}" alt="Ảnh bìa">'
        if thumb_url else ""
    )

    return f"""<div class="bk-card {'top' if top else ''}">
 <div class="bk-row">
  {thumb_html}
  <div class="bk-main">
   <span class="bk-score {lv}">{score:.0f}% khớp</span>
   <div class="bk-title">{esc(b.get("title", ""))}</div>{sub}
   <div class="bk-bar {lv}"><div style="width:{min(score, 100):.0f}%"></div></div>
   <div class="bk-meta">👤 {esc(b.get("author", "(không rõ)"))}</div>
   <div class="bk-meta">{meta}{isbn}</div>{desc}
   <div class="bk-actions">
    {"".join(action_links)}
    <span class="bk-source">{esc(source)}</span>
   </div>
   <div class="bk-label">Từ khóa khớp</div>{chips(matched, "g")}
  </div>
 </div>
</div>"""


def scan(img, fast, min_score=70):
    if img is None:
        return EMPTY, ""
    try:
        r = recognize(img, fast, min_score)
    except Exception as e:
        traceback.print_exc()
        return banner(f"⚠️ Có lỗi khi xử lý ảnh: {esc(str(e))}", "low"), ""
    if r is None:
        return banner("⚠️ Không đọc được chữ nào trên ảnh. Thử ảnh rõ nét, đủ sáng hơn.", "low"), ""
    res = r["results"]
    if res:
        b, sc = res[0]["book"], res[0]["score"]
        if sc >= 90:
            head = banner(f'✅ Nhận diện: <b>{esc(b["title"])}</b> — {esc(b.get("author", ""))}')
        else:
            head = banner(f'🤔 Gợi ý gần nhất: <b>{esc(b["title"])}</b> — {esc(b.get("author", ""))}', "mid")
        cards = "".join(book_card(x, top=(i == 0)) for i, x in enumerate(res))
    else:
        head = banner(f"❓ Không tìm thấy sách phù hợp từ ảnh này (kể cả trên Google Books). "
                      "Thử chụp rõ nét hơn hoặc xem văn bản OCR bên dưới.", "low")
        cards = ""
    foot = (f'<div class="bk-foot">⏱ OCR {r["t_ocr"]:.1f}s · tìm sách {r["t_search"]:.1f}s'
            f' · độ tin cậy OCR {r["conf"]:.0f}% · {len(BOOKS)} sách trong CSDL</div>')
    out = f'{head}<div class="bk-label">Từ khóa rút ra</div>{chips(r["keywords"][:8])}{cards}{foot}'
    return out, r["text"]


def search(q):
    if not q or not q.strip():
        return EMPTY
    results = bco.search_by_query(q, books=BOOKS, top_k=5)
    if not results or results[0]["score"] < 80:
        online = online_fallback(q, from_ocr=False)
        seen = {bco.normalize(x["book"]["title"]) for x in results}
        results = sorted(
            results + [x for x in online if bco.normalize(x["book"]["title"]) not in seen],
            key=lambda x: x["score"],
            reverse=True,
        )[:5]
    if not results:
        return banner("❓ Không tìm thấy sách phù hợp.", "low")
    return "".join(book_card(x, top=(i == 0)) for i, x in enumerate(results))


def start(img):  # bấm Quét: khóa nút, hiện trạng thái đang chạy
    if img is None:
        return gr.update(), EMPTY, ""
    return gr.update(value="⏳ Đang quét…", interactive=False), LOADING, ""


def finish():
    return gr.update(value="🔍 Quét bìa sách", interactive=True)


def clear():
    return None, EMPTY, "", gr.update(value="🔍 Quét bìa sách", interactive=True)


with gr.Blocks(title="Nhận diện sách từ ảnh bìa") as demo:
    gr.HTML(HEADER)
    with gr.Tabs():
        with gr.Tab("📷 Quét bìa sách"):
            with gr.Row():
                with gr.Column(scale=2):
                    img = gr.Image(type="pil", label="Ảnh bìa sách", height=360)
                    btn = gr.Button("🔍 Quét bìa sách", variant="primary", size="lg", elem_id="scan-btn")
                    clr = gr.Button("🗑 Xóa ảnh và kết quả")
                    with gr.Accordion("Tùy chọn", open=False):
                        thr = gr.Slider(40, 95, value=70, step=5, label="Ngưỡng % khớp tối thiểu (cao hơn = ít nhận nhầm)")
                        fast = gr.Checkbox(label="Chế độ nhanh (bỏ OCR thử lại khi ảnh khó, nhanh hơn nhưng kém chính xác)", value=False)
                with gr.Column(scale=3):
                    out = gr.HTML(EMPTY)
                    with gr.Accordion("Xem văn bản OCR", open=False):
                        ocr_text = gr.Textbox(show_label=False, lines=8)
            btn.click(start, img, [btn, out, ocr_text], queue=False) \
               .then(scan, [img, fast, thr], [out, ocr_text]) \
               .then(finish, None, btn)
            img.upload(lambda: (EMPTY, ""), None, [out, ocr_text])  # ảnh mới: xóa kết quả cũ, chờ bấm Quét
            clr.click(clear, None, [img, out, ocr_text, btn])
        with gr.Tab("🔎 Tìm theo tên"):
            q = gr.Textbox(label="Tên sách hoặc tác giả", placeholder="vd: mắt biếc, nguyễn nhật ánh")
            qbtn = gr.Button("Tìm", variant="primary")
            qout = gr.HTML(EMPTY)
            qbtn.click(search, q, qout)
            q.submit(search, q, qout)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.queue().launch(server_name="0.0.0.0", server_port=port)
