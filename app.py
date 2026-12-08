"""Tìm sách từ ảnh bìa: Tesseract + underthesea -> books.json -> AI Gemini (nếu cần) -> tra online."""
import html, json, os, re, sys, traceback, time, unicodedata
from urllib.parse import quote_plus

import gradio as gr
import pytesseract
import requests
from PIL import Image, ImageOps, ImageFilter, ImageEnhance
from rapidfuzz import fuzz
from underthesea import chunk

sys.stdout.reconfigure(line_buffering=True)  # in log ra ngay trên Render
os.environ["OMP_THREAD_LIMIT"] = "1"  # Tesseract chạy nhanh hơn trên máy ít CPU
BOOKS_KEY = os.environ.get("GOOGLE_BOOKS_API_KEY")
GEMINI_NOTE = "Gemini đã được tắt; ứng dụng dùng Tesseract OCR và tra cứu sách trực tuyến."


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
    """OCR nhiều cách xử lý ảnh và nhiều chế độ bố cục để tăng khả năng đọc bìa."""
    # Chuẩn hóa ảnh và phóng to: chữ nhỏ trên bìa thường khó nhận diện.
    original = ImageOps.exif_transpose(img).convert("RGB")
    gray = ImageOps.grayscale(original)
    target_width = 1800
    if gray.width < target_width:
        new_height = max(1, int(gray.height * target_width / gray.width))
        gray = gray.resize((target_width, new_height), Image.Resampling.LANCZOS)

    gray = ImageOps.autocontrast(gray, cutoff=1)
    gray = ImageEnhance.Contrast(gray).enhance(1.35)
    sharp = gray.filter(ImageFilter.UnsharpMask(radius=2, percent=160, threshold=3))

    # Tạo các phiên bản ảnh: xám rõ nét, làm nét, nhị phân ở hai ngưỡng.
    variants = [gray, sharp]
    for threshold in (145, 180):
        bw = sharp.point(lambda px, t=threshold: 255 if px > t else 0)
        variants.append(bw)

    # PSM 6: một khối chữ; 11/12: chữ rải rác; 3: tự phân tích bố cục.
    psms = (6, 11, 12, 3)
    languages = ("vie+eng", "vie", "eng")
    collected = []
    seen = set()

    for im in variants:
        for psm in psms:
            text = ""
            last_error = None
            for lang in languages:
                try:
                    text = pytesseract.image_to_string(
                        im,
                        lang=lang,
                        config=f"--oem 3 --psm {psm} -c preserve_interword_spaces=1",
                        timeout=12,
                    )
                    if text.strip():
                        break
                except Exception as exc:
                    last_error = exc
            if not text.strip() and last_error:
                print("Tesseract OCR lỗi:", str(last_error)[:250])

            for line in text.splitlines():
                line = re.sub(r"\s+", " ", line).strip()
                key = plain(line)
                if len(key) >= 3 and key not in seen:
                    seen.add(key)
                    collected.append(line)

            # Trả kết quả sau từng lượt để scan() có thể kiểm tra tên sách sớm.
            if collected:
                yield "\n".join(collected)


def keywords(text):
    try:
        found = [w for w, _, tag in chunk(text.replace("\n", " . ")) if tag == "B-NP" and len(w) > 3]
    except Exception:
        traceback.print_exc()
        found = []
    return list(dict.fromkeys(found))[:8]


def read_gemini(img):
    """Tắt gọi Gemini; việc đọc bìa được chuyển sang Tesseract OCR."""
    global GEMINI_NOTE
    GEMINI_NOTE = "Gemini đã tắt; đang dùng Tesseract OCR."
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
            p = plain(f)
            if not p:
                continue
            if f" {key} " in f" {p} ":
                score = 100
            else:
                score = fuzz.token_set_ratio(key, p)
            best = max(best, score)
        if best >= 75:
            out.append((best, b))
    return sorted(out, key=lambda x: (-x[0], x[1]["title"]))[:limit]


# ---------- Tra cứu online ----------
def _google_books(q, lang=None):
    """Tra Google Books và lấy ảnh bìa từ nhiều trường/nguồn có thể có."""
    params = {"q": q, "maxResults": 20, "printType": "books"}
    if lang:
        params["langRestrict"] = lang
    if BOOKS_KEY:
        params["key"] = BOOKS_KEY
    r = requests.get(
        "https://www.googleapis.com/books/v1/volumes", params=params,
        timeout=12, headers={"User-Agent": "BookCoverOCR/1.0"}
    )
    r.raise_for_status()
    out = []
    for item in r.json().get("items", []):
        v = item.get("volumeInfo", {})
        images = v.get("imageLinks", {}) or {}
        image = (images.get("extraLarge") or images.get("large") or
                 images.get("medium") or images.get("thumbnail") or
                 images.get("smallThumbnail") or "")
        image = image.replace("http://", "https://") if image else ""
        identifiers = v.get("industryIdentifiers", []) or []
        isbn = next((x.get("identifier") for x in identifiers
                     if x.get("type") in ("ISBN_13", "ISBN_10") and x.get("identifier")), "")
        if not image and isbn:
            image = "https://covers.openlibrary.org/b/isbn/" + quote_plus(isbn) + "-M.jpg"
        if not image and item.get("id"):
            image = ("https://books.google.com/books/content?id=" + quote_plus(item["id"])
                     + "&printsec=frontcover&img=1&zoom=2&source=gbs_api")
        out.append({
            "title": v.get("title", ""),
            "author": ", ".join(v.get("authors", [])),
            "category": " · ".join(x for x in (v.get("publisher"), str(v.get("publishedDate", ""))[:4]) if x),
            "link": v.get("infoLink", ""),
            "image": image
        })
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
    """Tìm nhiều biến thể trên Google Books + Open Library và ưu tiên bản ghi có ảnh."""
    base = (title or query or "").strip()
    if not base:
        return []
    aliases = {
        "tra hoa nu": [
            "La Dame aux camélias",
            "La Dame aux camelias Alexandre Dumas fils",
            "The Lady of the Camellias Alexandre Dumas",
            "Camille Alexandre Dumas fils",
        ],
    }
    variants = [
        f'intitle:"{base}"' + (f' inauthor:"{author}"' if author else ""),
        f'"{base}"', f"{base} {author}".strip(), base,
    ]
    normalized = plain(base)
    for alias_key, alias_queries in aliases.items():
        if alias_key in normalized:
            variants.extend(alias_queries)
    variants = list(dict.fromkeys(x.strip() for x in variants if x and x.strip()))
    found = {}

    def add_books(items):
        for book in items or []:
            name = (book.get("title") or "").strip()
            if not name:
                continue
            key = plain(name)
            if not key:
                continue
            merged = dict(found.get(key, {}))
            for field, value in book.items():
                if value and (not merged.get(field) or field == "image"):
                    merged[field] = value
            found[key] = merged

    for lang in ("vi", None):
        for q in variants:
            try:
                add_books(_google_books(q, lang))
            except Exception as e:
                response = getattr(e, "response", None)
                print("Google Books lỗi:", type(e).__name__,
                      getattr(response, "status_code", ""),
                      (getattr(response, "text", "") or str(e))[:300])
    for q in variants:
        clean_q = q.replace('intitle:"', "").replace('inauthor:"', "").replace('"', "")
        try:
            add_books(_open_library(clean_q))
        except Exception as e:
            print("Open Library lỗi:", type(e).__name__, str(e)[:300])

    key = plain(base)
    ranked = sorted(found.values(), key=lambda b: (
        -max(fuzz.token_set_ratio(key, plain(b.get("title", ""))),
             fuzz.token_set_ratio(key, plain(b.get("title", "") + " " + b.get("author", ""))) * 0.9),
        not bool(b.get("image")), b.get("title", "").lower()
    ))
    return ranked[:30]

# ---------- Hiển thị ----------
def show(heading, items=(), tone="info"):
    e = lambda s: html.escape(str(s or ""))
    cards = ""
    for b in items:
        link = b.get("link") or "https://www.google.com/search?tbm=bks&q=" + quote_plus(
            f'{b.get("title", "")} {b.get("author", "")}')
        site = "Open Library" if "openlibrary.org" in link else "Google Books"
        pic = (
            f'<img src="{e(b["image"])}" alt="Ảnh bìa sách" loading="lazy" '
            f'onerror="this.onerror=null;this.style.display=\'none\';">'
            if b.get("image") else
            f'<div class="noimg c{len(str(b.get("title"))) % 4}"><span>{e(b.get("title"))}</span></div>'
        )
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
        results[key] = {**online, **b, "match": max(sc, online.get("match", 0))}
    ranked = sorted(results.values(), key=lambda b: (-b["match"], -len(b["title"])))[:3]

    note = f"[OCR] {GEMINI_NOTE}\n\n" + (f"AI đọc: {title} - {author}" if title else f"Từ khóa: {', '.join(keywords(text))}\n\n{text}")
    if ranked and ranked[0]["match"] >= 85:
        return show("✅ Khớp với tên sách trên bìa", ranked, "good"), note
    if ranked:
        return show("🤔 Có thể là một trong các cuốn sau", ranked, "maybe"), note
    if title:
        return show("🤖 AI đọc từ bìa, chưa xác minh được", [{"title": title, "author": author}], "maybe"), note
    tip = "OCR chưa đọc rõ chữ trên bìa. Bạn có thể tìm theo chữ đọc được hoặc nhập tên sách ở ô bên dưới."
    if clean.strip():
        encoded = quote_plus(clean[:120])
        fallback = [
            {"title": "Tìm phần chữ OCR đọc được trên Google Books",
             "author": clean[:180],
             "category": "Kết quả tìm kiếm dự phòng",
             "link": f"https://www.google.com/search?tbm=bks&q={encoded}"},
            {"title": "Tìm phần chữ OCR đọc được trên Open Library",
             "author": clean[:180],
             "category": "Kết quả tìm kiếm dự phòng",
             "link": f"https://openlibrary.org/search?q={encoded}"}
        ]
        return show(f"⚠️ Chưa xác định chắc tên sách. {tip}", fallback, "maybe"), note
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
        sc = fuzz.token_set_ratio(key, plain(f'{b["title"]} {b.get("author", "")}'))
        k = plain(b["title"])
        have = results.get(k, {})
        results[k] = {**b, **have, "match": max(sc, have.get("match", 0))}
    items = sorted(results.values(), key=lambda b: (-b["match"], b["title"]))[:12]
    if not items:
        # API có thể tạm thời không trả kết quả hoặc bị giới hạn truy cập.
        # Vẫn cung cấp liên kết tìm kiếm trực tiếp để người dùng không bị cụt luồng.
        encoded = quote_plus(q)
        fallback = [
            {"title": f'Tìm "{q}" trên Google Books',
             "author": "Mở trang kết quả tìm kiếm sách",
             "category": "Tìm kiếm trực tiếp",
             "link": f"https://books.google.com/books?q={encoded}"},
            {"title": f'Tìm "{q}" trên Google Books (web)',
             "author": "Mở kết quả tìm kiếm",
             "category": "Tìm kiếm trực tiếp",
             "link": f"https://www.google.com/search?tbm=bks&q={encoded}"},
            {"title": f'Tìm "{q}" trên Open Library',
             "author": "Mở kết quả tìm kiếm",
             "category": "Tìm kiếm trực tiếp",
             "link": f"https://openlibrary.org/search?q={encoded}"}
        ]
        return show("⚠️ API chưa trả kết quả. Bạn vẫn có thể mở các nguồn tìm sách sau:", fallback, "maybe")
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
            f'<span class="pill">Đọc bìa: Tesseract OCR</span></div>')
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
