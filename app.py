"""Tìm sách từ ảnh bìa: Tesseract + underthesea -> books.json -> AI Gemini (nếu cần) -> tra online."""
import html, json, os, re, sys, traceback, time, unicodedata
from urllib.parse import quote_plus
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor

import gradio as gr
import pytesseract
import requests
from PIL import Image, ImageOps
from rapidfuzz import fuzz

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
    """Chỉ đọc dữ liệu cục bộ; không import lại module app gây tải chậm/đệ quy."""
    try:
        with open("books.json", encoding="utf-8") as f:
            books = json.load(f)
        if not isinstance(books, list):
            print("books.json không có dạng danh sách.")
            return []
    except FileNotFoundError:
        print("Không tìm thấy books.json; tiếp tục chạy với danh sách rỗng.")
        return []
    except Exception as exc:
        print("Không đọc được books.json:", str(exc)[:200])
        return []

    unique = {}
    for book in books:
        if isinstance(book, dict) and book.get("title"):
            unique[plain(book["title"])] = book
    return list(unique.values())

BOOKS = load_books()


# ---------- Đọc bìa ----------
def read_tesseract(img):
    """OCR gọn: một lượt chính, tối đa một lượt dự phòng khi chữ quá ít."""
    if img is None:
        return

    im = ImageOps.exif_transpose(img).convert("RGB")
    im.thumbnail((1400, 1400), Image.Resampling.LANCZOS)

    # Chỉ phóng to ảnh nhỏ vừa phải; tránh ảnh 1800px quá nặng trên Render.
    if im.width < 900:
        h = max(1, int(im.height * 900 / max(1, im.width)))
        im = im.resize((900, h), Image.Resampling.BILINEAR)

    gray = ImageOps.grayscale(im)
    gray = ImageOps.autocontrast(gray)
    config = "--oem 1 --psm 11 -c preserve_interword_spaces=1"

    text = ""
    try:
        text = pytesseract.image_to_string(
            gray, lang="vie+eng", config=config, timeout=7
        ).strip()
    except Exception as exc:
        print("OCR lượt chính:", str(exc)[:180])
        # Chỉ fallback sang tiếng Anh khi bộ dữ liệu vie+eng không cài.
        try:
            text = pytesseract.image_to_string(
                gray, lang="eng", config=config, timeout=5
            ).strip()
        except Exception as fallback_exc:
            print("OCR fallback:", str(fallback_exc)[:180])

    if len(plain(text)) < 8:
        try:
            # Một lượt thứ hai chỉ chạy khi kết quả đầu tiên gần như trống.
            retry = pytesseract.image_to_string(
                gray, lang="vie+eng",
                config="--oem 1 --psm 6", timeout=5
            ).strip()
            if len(plain(retry)) > len(plain(text)):
                text = retry
        except Exception as exc:
            print("OCR lượt dự phòng:", str(exc)[:180])

    if text:
        yield text


def keywords(text):
    """Lấy vài dòng có chữ làm từ khóa, không nạp mô hình NLP nặng."""
    lines = []
    for line in (text or "").splitlines():
        line = re.sub(r"[^0-9A-Za-zÀ-ỹĐđ ]+", " ", line)
        line = re.sub(r"\\s+", " ", line).strip()
        if len(plain(line)) >= 4 and line not in lines:
            lines.append(line)
    return lines[:8]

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
    """Tìm Google Books; lấy ảnh bìa tốt nhất có thể từ metadata/ISBN."""
    params = {"q": q, "maxResults": 20, "printType": "books"}
    if lang:
        params["langRestrict"] = lang
    if BOOKS_KEY:
        params["key"] = BOOKS_KEY
    response = requests.get(
        "https://www.googleapis.com/books/v1/volumes",
        params=params, timeout=(2.5, 6),
        headers={"User-Agent": "BookCoverOCR/1.0"}
    )
    response.raise_for_status()
    out = []
    for item in response.json().get("items", []):
        info = item.get("volumeInfo", {}) or {}
        images = info.get("imageLinks", {}) or {}
        image = (images.get("extraLarge") or images.get("large") or
                 images.get("medium") or images.get("thumbnail") or
                 images.get("smallThumbnail") or "")
        if image:
            image = image.replace("http://", "https://")
        identifiers = info.get("industryIdentifiers", []) or []
        isbn = next((x.get("identifier") for x in identifiers
                     if x.get("type") in ("ISBN_13", "ISBN_10") and x.get("identifier")), "")
        if not image and isbn:
            image = f"https://covers.openlibrary.org/b/isbn/{quote_plus(isbn)}-M.jpg"
        if not image and item.get("id"):
            image = ("https://books.google.com/books/content?id=" + quote_plus(item["id"])
                     + "&printsec=frontcover&img=1&zoom=2&source=gbs_api")
        out.append({
            "title": info.get("title", ""),
            "author": ", ".join(info.get("authors", [])),
            "category": " · ".join(x for x in (
                info.get("publisher"), str(info.get("publishedDate", ""))[:4]
            ) if x),
            "link": info.get("infoLink", ""),
            "image": image,
        })
    return out


def _open_library(q):
    response = requests.get(
        "https://openlibrary.org/search.json",
        params={"q": q, "limit": 15,
                "fields": "key,title,author_name,cover_i,first_publish_year,isbn"},
        timeout=(2.5, 6), headers={"User-Agent": "BookCoverOCR/1.0"}
    )
    response.raise_for_status()
    out = []
    for doc in response.json().get("docs", []):
        cover = doc.get("cover_i")
        isbn = (doc.get("isbn") or [None])[0]
        image = (f"https://covers.openlibrary.org/b/id/{cover}-L.jpg" if cover else
                 f"https://covers.openlibrary.org/b/isbn/{isbn}-L.jpg" if isbn else "")
        out.append({
            "title": doc.get("title", ""),
            "author": ", ".join((doc.get("author_name") or [])[:3]),
            "category": " · ".join(x for x in (
                "Open Library", str(doc.get("first_publish_year") or "")
            ) if x),
            "link": "https://openlibrary.org" + doc["key"] if doc.get("key") else "",
            "image": image,
        })
    return out


@lru_cache(maxsize=256)
def _search_online_cached(query):
    """Tìm nhiều biến thể trên hai nguồn song song; cache theo từ khóa gốc."""
    base = (query or "").strip()
    if not base:
        return ()

    normalized = plain(base)
    google_queries = [base, f'intitle:"{base}"']
    open_queries = [base]

    # Tên dịch và tên nguyên tác: luôn giữ cả truy vấn tiếng Việt, không thay thế nó.
    aliases = {
        "tra hoa nu": [
            "La Dame aux camélias Alexandre Dumas fils",
            'intitle:"La Dame aux camélias"',
            "The Lady of the Camellias Alexandre Dumas",
            "Camille Alexandre Dumas fils",
        ],
        "dame aux camelias": ["Trà hoa nữ Alexandre Dumas", "The Lady of the Camellias"],
    }
    for alias_key, values in aliases.items():
        if alias_key in normalized:
            google_queries.extend(values[:3])
            open_queries.extend(values[:2])
            break

    # Tìm bản tiếng Việt trước nhưng vẫn có lượt không giới hạn ngôn ngữ.
    jobs = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for q in dict.fromkeys(google_queries):
            jobs.append(("Google Books", q, pool.submit(_google_books, q)))
        # Chỉ gọi thêm một truy vấn ngôn ngữ vi nếu query gốc có dấu tiếng Việt.
        if any(ord(ch) > 127 for ch in base):
            jobs.append(("Google Books vi", base, pool.submit(_google_books, base, "vi")))
        for q in dict.fromkeys(open_queries):
            jobs.append(("Open Library", q, pool.submit(_open_library, q)))

        found = {}
        for source, q, future in jobs:
            try:
                books = future.result()
            except Exception as exc:
                print(f"{source} lỗi [{q}]: {type(exc).__name__}: {str(exc)[:180]}")
                continue
            for book in books or []:
                title = (book.get("title") or "").strip()
                if not title:
                    continue
                # Giữ các ấn bản khác tác giả/năm, nhưng gộp bản ghi trùng.
                key = plain(title) + "|" + plain(book.get("author", ""))
                previous = found.get(key, {})
                merged = dict(previous)
                for field, value in book.items():
                    if value and (not merged.get(field) or (field == "image" and value)):
                        merged[field] = value
                found[key] = merged

    # Xếp hạng theo tiêu đề trước, tác giả sau; ưu tiên kết quả có ảnh khi điểm ngang nhau.
    ranked = sorted(found.values(), key=lambda b: (
        -max(fuzz.token_set_ratio(normalized, plain(b.get("title", ""))),
             0.82 * fuzz.token_set_ratio(normalized,
                 plain(b.get("title", "") + " " + b.get("author", "")))),
        not bool(b.get("image")), b.get("title", "").lower()
    ))
    return tuple(ranked[:40])


def search_online(query, title="", author=""):
    # Không bỏ mất tên gốc OCR; tác giả chỉ được dùng bổ sung nếu có.
    base = (title or query or "").strip()
    if not base:
        return []
    if author and plain(author) not in plain(base):
        base = f"{base} {author}".strip()
    return [dict(book) for book in _search_online_cached(base)]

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
                if (found and found[0][0] >= 85):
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
        merged = dict(b)
        merged.update({field: value for field, value in have.items() if value not in (None, "")})
        if b.get("image") and not merged.get("image"):
            merged["image"] = b["image"]
        if b.get("link") and not merged.get("link"):
            merged["link"] = b["link"]
        results[k] = {**merged, "match": max(sc, have.get("match", 0))}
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
