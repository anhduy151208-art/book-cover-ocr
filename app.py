"""Tìm sách từ ảnh bìa: Tesseract + underthesea -> books.json -> AI Gemini (nếu cần) -> tra online."""
import base64, html, io, json, os, re, sys, traceback, time, unicodedata
from urllib.parse import quote_plus

import gradio as gr
import pytesseract
import requests
from PIL import Image, ImageOps
from rapidfuzz import fuzz
from underthesea import chunk

sys.stdout.reconfigure(line_buffering=True)  # in log ra ngay trên Render
os.environ["OMP_THREAD_LIMIT"] = "1"  # Tesseract chạy nhanh hơn trên máy ít CPU
GEMINI_KEY = os.environ.get("GEMINI_API_KEY")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
BOOKS_KEY = os.environ.get("GOOGLE_BOOKS_API_KEY")
GEMINI_NOTE = ""  # trạng thái lần gọi Gemini gần nhất, hiện trong ô "Chữ đọc được"


def plain(s):
    """Chữ thường, bỏ dấu, bỏ ký tự lạ."""
    s = unicodedata.normalize("NFD", str(s or "").lower().replace("đ", "d"))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return " ".join(re.findall(r"[a-z0-9]+", s))


def load_books():
    with open("books.json", encoding="utf-8") as f:
        books = json.load(f)
    try:  # 12 sách mẫu trong file cũ của nhóm (nếu còn)
        import book_cover_ocr
        books += book_cover_ocr.load_books()
    except Exception as e:
        print("Không nạp được sách mẫu:", e)
    return list({plain(b["title"]): b for b in books}.values())


BOOKS = load_books()


# ---------- Đọc bìa ----------
def read_tesseract(img):
    """Đọc từng lượt và trả chữ cộng dồn, để dừng sớm khi đã tìm ra sách."""
    g = ImageOps.autocontrast(img.convert("L"), cutoff=1)
    g = g.resize((900, int(g.height * 900 / g.width)))
    lines = []
    for im, psm in ((g, 3), (g, 11), (ImageOps.invert(g), 11)):
        text = pytesseract.image_to_string(im, lang="vie", config=f"--psm {psm}", timeout=20)
        lines += [l.strip() for l in text.splitlines() if len(plain(l)) >= 3]
        yield "\n".join(dict.fromkeys(lines))


def keywords(text):
    try:
        found = [w for w, _, tag in chunk(text.replace("\n", " . ")) if tag == "B-NP" and len(w) > 3]
    except Exception:
        traceback.print_exc()
        found = []
    return list(dict.fromkeys(found))[:8]


def read_gemini(img):
    """Trả về (tên sách, tác giả); ('', '') nếu không có key hoặc lỗi."""
    global GEMINI_NOTE
    GEMINI_NOTE = ""
    if not GEMINI_KEY:
        GEMINI_NOTE = "chưa có GEMINI_API_KEY"
        return "", ""
    small = img.convert("RGB")
    small.thumbnail((1200, 1200))
    buf = io.BytesIO()
    small.save(buf, "JPEG", quality=90)
    prompt = ('Trong ảnh có thể có nhiều sách. Hãy đọc cuốn sách nằm ở giữa hoặc nổi bật nhất. '
              'Trả về JSON {"title": "...", "author": "..."} đúng chữ in trên bìa (giữ nguyên dấu tiếng Việt). '
              "Chỉ để chuỗi rỗng khi thật sự không thấy chữ nào trên bìa.")
    body = {"contents": [{"parts": [
                {"text": prompt},
                {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(buf.getvalue()).decode()}}]}],
            "generationConfig": {"responseMimeType": "application/json"}}
    try:
        r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent",
                          headers={"x-goog-api-key": GEMINI_KEY}, json=body, timeout=40)
        if not r.ok:
            GEMINI_NOTE = f"lỗi {r.status_code} (model: {GEMINI_MODEL}): {r.text[:300]}"
            print("Gemini", GEMINI_NOTE)
            return "", ""
        raw = r.json()["candidates"][0]["content"]["parts"][0]["text"]
        GEMINI_NOTE = f"trả về {raw[:200]}"
        print("Gemini", GEMINI_NOTE)
        data = json.loads(raw)
        if isinstance(data, list):  # đôi khi model trả về danh sách
            data = data[0] if data else {}
        return str(data.get("title") or ""), str(data.get("author") or "")
    except Exception as e:
        GEMINI_NOTE = f"lỗi {type(e).__name__}: {e}"
        print("Gemini", GEMINI_NOTE)
        return "", ""


# ---------- Tìm sách ----------
def title_score(book_title, text):
    """0-100: tên sách xuất hiện bao nhiêu trong chữ đọc được."""
    title = plain(book_title.split(":")[0])
    words, have = title.split(), plain(text).split()
    if not words:
        return 0
    if f" {title} " in f" {' '.join(have)} ":
        return 100
    if len(words) < 3:  # tên ngắn phải khớp nguyên cụm
        return 0
    return 90 * sum(w in have for w in words) / len(words)


def cover_text(text):
    """Bỏ dòng giới thiệu kiểu 'Tác giả Đắc Nhân Tâm' để không nhận nhầm sách khác."""
    return "\n".join(l for l in text.splitlines() if "tac gia" not in plain(l))


def match_local(text):
    text = cover_text(text)
    scored = [(title_score(b["title"], text), b) for b in BOOKS]
    return sorted([x for x in scored if x[0] >= 60], key=lambda x: (-x[0], -len(x[1]["title"])))[:3]


def relevance(key, text):
    """0-100: mức liên quan giữa từ khóa đã chuẩn hóa và một đoạn chữ.
    Không dùng token_set_ratio vì nó cho 100 điểm khi đoạn chữ ngắn chỉ là tập con của từ khóa."""
    p = plain(text)
    if not p:
        return 0
    if f" {key} " in f" {p} ":
        return 100
    words, have = key.split(), p.split()
    cover = 100 * sum(w in have for w in words) / len(words)  # bao nhiêu từ khóa có trong đoạn chữ
    return max(fuzz.token_sort_ratio(key, p), 0.9 * cover if len(words) >= 2 else 0)


def local_search(q, limit=12):
    """Tìm trong toàn bộ books.json theo tên, phụ đề, tác giả, thể loại, từ khóa.
    Không phân biệt dấu, cho phép gõ thiếu chữ hoặc đảo thứ tự từ."""
    key = plain(q)
    if len(key) < 2:
        return []
    out = []
    for b in BOOKS:
        fields = [b.get("title"), b.get("subtitle"), b.get("author"), b.get("category")] + list(b.get("keywords", []))
        best = 0
        for f in fields:
            best = max(best, relevance(key, f))
        if best >= 75:
            out.append((best, b))
    return sorted(out, key=lambda x: (-x[0], x[1]["title"]))[:limit]


# ---------- Tra cứu online ----------
def _google_books(q, lang=None):
    """Một lần gọi Google Books. Ném lỗi nếu request thất bại."""
    params = {"q": q, "maxResults": 10, "printType": "books"}
    if lang:
        params["langRestrict"] = lang
    if BOOKS_KEY:
        params["key"] = BOOKS_KEY
    r = requests.get("https://www.googleapis.com/books/v1/volumes", params=params, timeout=8)
    r.raise_for_status()
    out = []
    for item in r.json().get("items", []):
        v = item.get("volumeInfo", {})
        out.append({"title": v.get("title", ""), "author": ", ".join(v.get("authors", [])),
                    "category": " · ".join(x for x in (v.get("publisher"), v.get("publishedDate", "")[:4]) if x),
                    "link": v.get("infoLink", ""),
                    "image": v.get("imageLinks", {}).get("thumbnail", "").replace("http://", "https://")})
    return out


def _open_library(q):
    r = requests.get("https://openlibrary.org/search.json", timeout=8,
                     params={"q": q, "limit": 10, "fields": "key,title,author_name,cover_i,first_publish_year"})
    r.raise_for_status()
    return [{"title": d.get("title", ""), "author": ", ".join(d.get("author_name", [])[:3]),
             "category": " · ".join(x for x in ("Open Library", str(d.get("first_publish_year") or "")) if x),
             "link": "https://openlibrary.org" + d["key"] if d.get("key") else "",
             "image": f"https://covers.openlibrary.org/b/id/{d['cover_i']}-M.jpg" if d.get("cover_i") else ""}
            for d in r.json().get("docs", [])]


def search_online(query, title="", author=""):
    """Thử nhiều cách tìm trên Google Books (ưu tiên sách tiếng Việt), rồi mới dùng Open Library."""
    if title:
        variants = [f'intitle:"{title}"' + (f' inauthor:"{author}"' if author else ""),
                    f"{title} {author}".strip(),
                    title]
    else:
        variants = [query]
    variants = list(dict.fromkeys(v for v in variants if v.strip()))

    out = []
    for q in variants:
        for lang in ("vi", None):  # tiếng Việt trước, rồi mọi ngôn ngữ
            try:
                out = _google_books(q, lang)
            except Exception as e:
                print("Google Books lỗi:", type(e).__name__, getattr(getattr(e, "response", None), "status_code", ""))
                out = []
            if out:
                break
        if out:
            break

    if not out:
        for q in variants:
            q = q.replace('intitle:"', "").replace('inauthor:"', "").replace('"', "")
            try:
                out = _open_library(q)
            except Exception as e:
                print("Open Library lỗi:", e)
                out = []
            if out:
                break
    return out


def find_cover(title, author=""):
    """Tìm ảnh bìa thật từ Google Books rồi Open Library. Trả '' nếu không có."""
    q = f"{title} {author}".strip()
    for fn in (lambda: _google_books(q, None), lambda: _open_library(q)):
        try:
            for b in fn():
                if b.get("image") and fuzz.token_set_ratio(plain(title), plain(b["title"])) >= 85:
                    return b["image"]
        except Exception as e:
            print("find_cover lỗi:", e)
    return ""


def to_data_uri(img):
    """Ảnh người dùng chụp, thu nhỏ, để dùng làm bìa dự phòng."""
    im = img.convert("RGB")
    im.thumbnail((400, 400))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


# ---------- Hiển thị ----------
def show(heading, items=(), tone="info"):
    e = lambda s: html.escape(str(s or ""))
    cards = ""
    for b in items:
        link = b.get("link") or "https://www.google.com/search?tbm=bks&q=" + quote_plus(
            f'{b.get("title", "")} {b.get("author", "")}')
        site = "Open Library" if "openlibrary.org" in link else "Google Books"
        pic = (f'<img src="{e(b["image"])}" alt="">' if b.get("image") else
               f'<div class="noimg c{len(str(b.get("title"))) % 4}"><span>{e(b.get("title"))}</span></div>')
        match = f'<span class="pct">{b["match"]:.0f}% khớp</span>' if b.get("match") else ""
        cards += (f'<div class="card">{pic}<div><div class="ttl">{e(b.get("title"))}</div>'
                  f'<div>👤 {e(b.get("author") or "(không rõ)")}</div><div class="meta">{e(b.get("category"))}</div>'
                  f'{match}<a href="{e(link)}" target="_blank" rel="noopener">Xem trên {site} →</a></div></div>')
    return f'<div class="banner {tone}">{e(heading)}</div>{cards}'


def scan(img):
    if img is None:
        return show("Hãy tải ảnh bìa sách lên."), ""
    img = ImageOps.exif_transpose(img)
    title, author = read_gemini(img)
    if title.isupper():
        title = title.title()  # "TRĂM NĂM CÔ ĐƠN" -> "Trăm Năm Cô Đơn"
    if author.isupper():
        author = author.title()
    text = ""
    if not title:
        start = time.time()
        try:
            for text in read_tesseract(img):
                found = match_local(text)
                if (found and found[0][0] >= 85) or time.time() - start > 15:
                    break  # đã tìm ra, hoặc quá lâu thì dừng
        except Exception:
            traceback.print_exc()
    clean = cover_text(text)
    local = match_local(text)
    if title:
        query = f"{title} {author}".strip()
        # token_set_ratio giúp khớp cả khi Google có thêm phụ đề sau tên sách
        score = lambda b: max(fuzz.token_sort_ratio(plain(title), plain(b["title"])),
                              0.9 * fuzz.token_set_ratio(plain(title), plain(b["title"])))
        local = [(score(b), b) for b in BOOKS if score(b) >= 80]
    else:
        query = local[0][1]["title"] if local else " ".join(sorted(clean.splitlines(), key=len, reverse=True)[:2])[:100]
        score = lambda b: title_score(b["title"], clean)

    # Tra online rồi đối chiếu tên sách với chữ trên bìa
    results = {}
    for b in (search_online(query, title, author) if query.strip() else []):
        if score(b) >= 60:
            results.setdefault(plain(b["title"]), {**b, "match": score(b)})
    for sc, b in local:
        key = plain(b["title"])
        online = results.get(key, {})
        results[key] = {**online, **{k: v for k, v in b.items() if v},  # trường rỗng không ghi đè
                        "match": max(sc, online.get("match", 0))}
    ranked = sorted(results.values(), key=lambda b: (-b["match"], -len(b["title"])))[:3]

    # Thiếu ảnh bìa: tìm thêm, rồi dùng ảnh người dùng chụp nếu là kết quả khớp chắc chắn
    for i, b in enumerate(ranked):
        if not b.get("image"):
            b["image"] = find_cover(b["title"], b.get("author", "")) or (
                to_data_uri(img) if i == 0 and b["match"] >= 85 else "")

    note = f"[Gemini] {GEMINI_NOTE}\n\n" + (f"AI đọc: {title} - {author}" if title else f"Từ khóa: {', '.join(keywords(text))}\n\n{text}")
    if ranked and ranked[0]["match"] >= 85:
        return show("✅ Khớp với tên sách trên bìa", ranked, "good"), note
    if ranked:
        return show("🤔 Có thể là một trong các cuốn sau", ranked, "maybe"), note
    if title:
        return show("🤖 AI đọc từ bìa, chưa tra được online (kiểm tra GOOGLE_BOOKS_API_KEY)",
                    [{"title": title, "author": author, "image": to_data_uri(img)}], "maybe"), note
    tip = ("Chụp thẳng, đủ sáng, hoặc gõ tên sách vào ô bên dưới." if GEMINI_KEY else
           "AI đang tắt nên chưa đọc được chữ viết tay hay chữ kiểu. Hãy gõ tên sách vào ô bên dưới.")
    return show(f"❓ Chưa nhận ra. {tip}", tone="bad"), note


def search(q):
    """Tìm trong toàn bộ sách có sẵn + Google Books/Open Library (cả theo tên, tác giả, chủ đề)."""
    q = (q or "").strip()
    key = plain(q)
    if len(key) < 2:
        return show("Hãy nhập tên sách hoặc tác giả.")
    results = {}
    for sc, b in local_search(q):
        results[plain(b["title"])] = {**b, "match": sc}
    for b in search_online(q):
        if not b.get("title"):
            continue
        # Không loại kết quả online nữa để tìm được cả theo chủ đề/thể loại;
        # điểm khớp chỉ dùng để sắp xếp.
        sc = max(relevance(key, b["title"]), relevance(key, f'{b["title"]} {b.get("author", "")}'))
        k = plain(b["title"])
        have = results.get(k, {})
        results[k] = {**b, **{kk: v for kk, v in have.items() if v}, "match": max(sc, have.get("match", 0))}
    items = sorted(results.values(), key=lambda b: (-b["match"], b["title"]))[:12]
    if not items:
        return show("❓ Không tìm thấy. Thử gõ ít từ hơn, hoặc chỉ gõ tên tác giả.", tone="bad")
    return show(f"📚 {len(items)} kết quả", items, "good")


CSS = """
footer{display:none!important}
.gradio-container{max-width:1040px!important;margin:auto!important}
.hero{padding:34px 36px;border-radius:24px;background:#1f3d36;margin-bottom:8px}
.hero h1{font-family:'Playfair Display',serif;font-size:38px;margin:0;color:#fbf6ec!important}
.hero p{margin:8px 0 14px;color:#cfded7!important;font-size:16px}
.pill{display:inline-block;padding:4px 14px;border-radius:99px;font-size:13px;margin-right:8px;background:#ffffff1f;color:#fbf6ec}
.banner{padding:12px 18px;border-radius:14px;font-weight:600;background:#e6efe9;color:#1f3d36}
.banner.maybe{background:#fcefd5;color:#7a5200}
.banner.bad{background:#fbe3dd;color:#8c2f1b}
.card{display:flex;gap:20px;margin-top:14px;padding:18px;border-radius:18px;background:#fff;color:#26211c;box-shadow:0 6px 22px #3d2c1414}
.card img,.card .noimg{width:96px;height:140px;border-radius:4px 10px 10px 4px;flex:none;object-fit:cover;box-shadow:4px 5px 12px #0003}
.card .noimg{display:flex;align-items:center;justify-content:center;text-align:center;padding:8px;box-sizing:border-box;overflow:hidden;border-left:6px solid #0003}
.card .noimg span{font-family:'Playfair Display',serif;font-size:13px;line-height:1.35;color:#fff}
.c0{background:#9c3d2e}.c1{background:#2f5d50}.c2{background:#30486e}.c3{background:#8a6a24}
.card .ttl{font-family:'Playfair Display',serif;font-size:22px;font-weight:700;line-height:1.3;margin-bottom:6px}
.card .meta{color:#857b70;font-size:13px;margin:2px 0 10px}
.card .pct{display:inline-block;margin-right:12px;padding:3px 11px;border-radius:99px;background:#e6efe9;color:#1f3d36;font-size:13px;font-weight:600}
.card a{color:#b0492f!important;font-weight:600;text-decoration:none}
@media(max-width:600px){.hero{padding:24px 20px}.hero h1{font-size:28px}.card{gap:14px;padding:14px}.card img,.card .noimg{width:74px;height:110px}}
"""
HEAD = '<link href="https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&display=swap" rel="stylesheet">'
COLORS = {"body_background_fill": "#f7f1e6", "block_background_fill": "#fffdf9", "body_text_color": "#26211c",
          "input_background_fill": "#ffffff", "button_primary_background_fill": "#b0492f",
          "button_primary_background_fill_hover": "#93391f", "button_primary_text_color": "#ffffff",
          "block_label_background_fill": "#efe6d6", "block_label_text_color": "#4a3f33",
          "block_title_background_fill": "#efe6d6", "block_title_text_color": "#4a3f33",
          "block_border_color": "#e8ddca"}
THEME = gr.themes.Soft(primary_hue="orange", neutral_hue="stone", radius_size="lg",
                       font=[gr.themes.GoogleFont("Be Vietnam Pro"), "sans-serif"]
                       ).set(**COLORS, **{k + "_dark": v for k, v in COLORS.items()})
EMPTY = '<div class="banner">📷 Tải ảnh bìa lên rồi bấm “Quét bìa sách”.</div>'


def show_clear():
    return gr.update(visible=True)


def hide_clear():
    return gr.update(visible=False)


with gr.Blocks(title="Tìm sách", css=CSS, theme=THEME, head=HEAD) as demo:
    gr.HTML(f'<div class="hero"><h1>📚 Tìm sách từ ảnh bìa</h1><p>Chụp bìa sách để tra cứu trên Google Books</p>'
            f'<span class="pill">{len(BOOKS)} sách có sẵn</span>'
            f'<span class="pill">AI đọc bìa: {"bật" if GEMINI_KEY else "tắt"}</span></div>')
    with gr.Tab("📷 Quét bìa"):
        with gr.Row(equal_height=False):
            with gr.Column(scale=2):
                image = gr.Image(type="pil", label="Ảnh bìa sách", height=400)
                button = gr.Button("🔍 Quét bìa sách", variant="primary", size="lg")
            with gr.Column(scale=3):
                result = gr.HTML(EMPTY)
                clear_btn = gr.Button("🗑️ Xóa ảnh và kết quả", variant="secondary", visible=False)
                manual = gr.Textbox(label="Không đúng? Gõ tên sách rồi nhấn Enter", placeholder="vd: Cùng cha mẹ già đi")
                with gr.Accordion("Chữ đọc được", open=False):
                    raw = gr.Textbox(show_label=False, lines=6)
        button.click(scan, image, [result, raw]).then(show_clear, None, clear_btn)
        manual.submit(search, manual, result).then(show_clear, None, clear_btn)
        clear_btn.click(lambda: (None, EMPTY, "", "", gr.update(visible=False)), None,
                        [image, result, raw, manual, clear_btn])
        image.change(lambda: (EMPTY, "", "", gr.update(visible=False)), None, [result, raw, manual, clear_btn])
    with gr.Tab("🔎 Tìm theo tên"):
        query = gr.Textbox(label="Tên sách, tác giả hoặc thể loại", placeholder="vd: Số đỏ, Nguyễn Nhật Ánh, kỹ năng sống")
        search_button = gr.Button("Tìm", variant="primary")
        found_box = gr.HTML()
        clear_btn2 = gr.Button("🗑️ Xóa kết quả", variant="secondary", visible=False)
        query.submit(search, query, found_box).then(show_clear, None, clear_btn2)
        search_button.click(search, query, found_box).then(show_clear, None, clear_btn2)
        clear_btn2.click(lambda: ("", "", gr.update(visible=False)), None, [query, found_box, clear_btn2])

if __name__ == "__main__":
    demo.queue().launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
