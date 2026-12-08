"""Tìm sách từ ảnh bìa: Tesseract + underthesea -> books.json -> AI Gemini (nếu cần) -> tra online."""
import base64, html, io, json, os, re, traceback, time, unicodedata
from urllib.parse import quote_plus

import gradio as gr
import pytesseract
import requests
from PIL import Image, ImageOps
from rapidfuzz import fuzz
from underthesea import chunk

os.environ["OMP_THREAD_LIMIT"] = "1"  # Tesseract chạy nhanh hơn trên máy ít CPU
GEMINI_KEY = os.environ.get("GEMINI_API_KEY")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
BOOKS_KEY = os.environ.get("GOOGLE_BOOKS_API_KEY")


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
    if not GEMINI_KEY:
        return "", ""
    small = img.convert("RGB")
    small.thumbnail((1200, 1200))
    buf = io.BytesIO()
    small.save(buf, "JPEG", quality=90)
    prompt = ('Đọc bìa sách trong ảnh. Trả về JSON {"title": "...", "author": "..."} đúng chữ in trên bìa. '
              "Không đọc được thì để chuỗi rỗng, không đoán.")
    body = {"contents": [{"parts": [
                {"text": prompt},
                {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(buf.getvalue()).decode()}}]}],
            "generationConfig": {"responseMimeType": "application/json"}}
    try:
        r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent",
                          headers={"x-goog-api-key": GEMINI_KEY}, json=body, timeout=40)
        r.raise_for_status()
        data = json.loads(r.json()["candidates"][0]["content"]["parts"][0]["text"])
        return str(data.get("title") or ""), str(data.get("author") or "")
    except Exception as e:
        print("Gemini lỗi:", e)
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


def search_online(query):
    out = []
    try:
        params = {"q": query, "maxResults": 5}
        if BOOKS_KEY:
            params["key"] = BOOKS_KEY
        r = requests.get("https://www.googleapis.com/books/v1/volumes", params=params, timeout=8)
        r.raise_for_status()
        for item in r.json().get("items", []):
            v = item.get("volumeInfo", {})
            out.append({"title": v.get("title", ""), "author": ", ".join(v.get("authors", [])),
                        "category": " · ".join(x for x in (v.get("publisher"), v.get("publishedDate", "")[:4]) if x),
                        "link": v.get("infoLink", ""),
                        "image": v.get("imageLinks", {}).get("thumbnail", "").replace("http://", "https://")})
    except Exception as e:
        print("Google Books lỗi:", type(e).__name__, getattr(getattr(e, "response", None), "status_code", ""))
    if not out:
        try:
            r = requests.get("https://openlibrary.org/search.json", params={"q": query, "limit": 5}, timeout=8)
            r.raise_for_status()
            out = [{"title": d.get("title", ""), "author": ", ".join(d.get("author_name", [])[:3]),
                    "category": "Open Library"} for d in r.json().get("docs", [])]
        except Exception as e:
            print("Open Library lỗi:", e)
    return out


# ---------- Hiển thị ----------
def show(heading, items=(), tone="info"):
    e = lambda s: html.escape(str(s or ""))
    cards = ""
    for b in items:
        link = b.get("link") or "https://www.google.com/search?tbm=bks&q=" + quote_plus(
            f'{b.get("title", "")} {b.get("author", "")}')
        pic = (f'<img src="{e(b["image"])}" alt="">' if b.get("image") else '<div class="noimg">📕</div>')
        match = f'<span class="pct">{b["match"]:.0f}% khớp</span>' if b.get("match") else ""
        cards += (f'<div class="card">{pic}<div><div class="ttl">{e(b.get("title"))}</div>'
                  f'<div>👤 {e(b.get("author") or "(không rõ)")}</div><div class="meta">{e(b.get("category"))}</div>'
                  f'{match}<a href="{e(link)}" target="_blank" rel="noopener">Xem trên Google Books →</a></div></div>')
    return f'<div class="banner {tone}">{e(heading)}</div>{cards}'


def scan(img):
    if img is None:
        return show("Hãy tải ảnh bìa sách lên."), ""
    img = ImageOps.exif_transpose(img)
    title, author = read_gemini(img)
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
        query = f"{title} {author}"
        score = lambda b: fuzz.token_sort_ratio(plain(title), plain(b["title"]))
        local = [(score(b), b) for b in BOOKS if score(b) >= 80]
    else:
        query = local[0][1]["title"] if local else " ".join(sorted(clean.splitlines(), key=len, reverse=True)[:2])[:100]
        score = lambda b: title_score(b["title"], clean)

    # Tra Google Books rồi đối chiếu tên sách với chữ trên bìa
    results = {}
    for b in (search_online(query) if query.strip() else []):
        if score(b) >= 60:
            results.setdefault(plain(b["title"]), {**b, "match": score(b)})
    for sc, b in local:
        key = plain(b["title"])
        online = results.get(key, {})
        results[key] = {**online, **b, "match": max(sc, online.get("match", 0))}
    ranked = sorted(results.values(), key=lambda b: (-b["match"], -len(b["title"])))[:3]

    note = f"AI đọc: {title} - {author}" if title else f"Từ khóa: {', '.join(keywords(text))}\n\n{text}"
    if ranked and ranked[0]["match"] >= 85:
        return show("✅ Khớp với tên sách trên bìa", ranked, "good"), note
    if ranked:
        return show("🤔 Có thể là một trong các cuốn sau", ranked, "maybe"), note
    if title:
        return show("🤖 AI đọc từ bìa, chưa xác minh được", [{"title": title, "author": author}], "maybe"), note
    tip = ("Chụp thẳng, đủ sáng, hoặc gõ tên sách vào ô bên dưới." if GEMINI_KEY else
           "AI đang tắt nên chưa đọc được chữ viết tay hay chữ kiểu. Hãy gõ tên sách vào ô bên dưới.")
    return show(f"❓ Chưa nhận ra. {tip}", tone="bad"), note


def search(q):
    q = (q or "").strip()
    key = plain(q)
    if len(key) < 2:
        return show("Hãy nhập tên sách hoặc tác giả.")
    local = [b for b in BOOKS if key in plain(f'{b["title"]} {b.get("author", "")}')]
    results = {plain(b["title"]): b for b in search_online(q)}
    for b in local[:10]:
        results[plain(b["title"])] = {**results.get(plain(b["title"]), {}), **b}
    items = sorted(results.values(), key=lambda b: -fuzz.WRatio(key, plain(f'{b["title"]} {b.get("author", "")}')))
    if not items:
        return show("❓ Không tìm thấy.", tone="bad")
    return show(f"📚 {len(items)} kết quả", items, "good")


CSS = """
footer{display:none!important}
.gradio-container{max-width:1040px!important;margin:auto!important}
.hero{text-align:center;padding:32px 16px 8px}
.hero h1{font-size:36px;font-weight:800;margin:0}
.hero p{opacity:.65;margin:6px 0}
.pill{display:inline-block;padding:3px 12px;border-radius:99px;font-size:13px;background:rgba(13,148,136,.14);margin:0 4px}
.banner{padding:12px 16px;border-radius:12px;font-weight:600;background:rgba(13,148,136,.12);border-left:5px solid #0d9488}
.banner.maybe{background:rgba(245,158,11,.14);border-color:#f59e0b}
.banner.bad{background:rgba(239,68,68,.10);border-color:#ef4444}
.card{display:flex;gap:16px;border-radius:16px;padding:16px;margin-top:12px;border:1px solid rgba(128,128,128,.22);box-shadow:0 4px 16px rgba(0,0,0,.07)}
.card img,.card .noimg{width:84px;height:122px;object-fit:cover;border-radius:8px;flex:none}
.card .noimg{display:flex;align-items:center;justify-content:center;font-size:34px;background:rgba(128,128,128,.12)}
.card .ttl{font-size:19px;font-weight:700}.card .meta{opacity:.6;font-size:13px}
.card a{display:inline-block;margin-top:8px;font-weight:600}
.card .pct{display:inline-block;margin-right:10px;padding:1px 9px;border-radius:99px;background:rgba(13,148,136,.16);font-size:13px}
"""
THEME = gr.themes.Soft(primary_hue="teal", neutral_hue="slate", radius_size="lg",
                       font=[gr.themes.GoogleFont("Be Vietnam Pro"), "sans-serif"])
EMPTY = '<div class="banner">📷 Tải ảnh bìa lên rồi bấm “Quét bìa sách”.</div>'

with gr.Blocks(title="Tìm sách", css=CSS, theme=THEME) as demo:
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
                manual = gr.Textbox(label="Không đúng? Gõ tên sách rồi nhấn Enter", placeholder="vd: Cùng cha mẹ già đi")
                with gr.Accordion("Chữ đọc được", open=False):
                    raw = gr.Textbox(show_label=False, lines=6)
        button.click(scan, image, [result, raw])
        manual.submit(search, manual, result)
        image.change(lambda: (EMPTY, "", ""), None, [result, raw, manual])
    with gr.Tab("🔎 Tìm theo tên"):
        query = gr.Textbox(label="Tên sách hoặc tác giả", placeholder="vd: Số đỏ")
        search_button = gr.Button("Tìm", variant="primary")
        found_box = gr.HTML()
        query.submit(search, query, found_box)
        search_button.click(search, query, found_box)

if __name__ == "__main__":
    demo.queue().launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
