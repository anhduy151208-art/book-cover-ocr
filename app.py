"""Backend FastAPI + PWA: ảnh bìa sách -> OCR (docTR) -> từ khóa (underthesea) -> tìm sách & Google Books."""
import importlib.util
import io
import os
import time
import traceback
from pathlib import Path
from urllib.parse import quote_plus

from fastapi import FastAPI, File, Form, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageOps

try:
    import torch
    torch.set_num_threads(1)
except Exception:
    pass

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

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
STATIC_DIR.mkdir(exist_ok=True)

BOOKS_FILE = os.environ.get("BOOKS_JSON", str(BASE_DIR / "books.json"))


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

STOP = set("""ban dich duoc doc viet nam yeu thich hien nay nxb nha xuat tai lan thu new edition
bestseller best seller first news international tac gia tong hop tp hcm hn cuon sach hay nhat moi
thoi dai dua den thanh cong""".split())


def ensure_pwa_icons():
    """Tạo sẵn bộ icon PNG cho PWA nếu chưa tồn tại."""
    targets = [(192, "icon-192.png"), (512, "icon-512.png"), (180, "apple-touch-icon.png")]
    if all((STATIC_DIR / name).is_file() for _, name in targets):
        return

    for size, name in targets:
        img = Image.new("RGBA", (size, size), (79, 70, 229, 255))
        draw = ImageDraw.Draw(img)

        for y in range(size):
            t = y / max(size - 1, 1)
            r = int(79 + (109 - 79) * t)
            g = int(70 + (40 - 70) * t)
            b = int(229 + (217 - 229) * t)
            draw.line([(0, y), (size, y)], fill=(r, g, b, 255))

        pad_x = int(size * 0.24)
        pad_y = int(size * 0.20)
        book_w = size - pad_x * 2
        book_h = size - pad_y * 2
        radius = max(8, int(size * 0.07))

        draw.rounded_rectangle(
            [pad_x, pad_y, pad_x + book_w, pad_y + book_h],
            radius=radius,
            fill=(255, 255, 255, 248),
        )
        spine_w = max(8, int(book_w * 0.16))
        draw.rounded_rectangle(
            [pad_x, pad_y, pad_x + spine_w + radius, pad_y + book_h],
            radius=radius,
            fill=(224, 231, 255, 255),
        )
        draw.rectangle(
            [pad_x + spine_w, pad_y, pad_x + spine_w + radius, pad_y + book_h],
            fill=(255, 255, 255, 248),
        )
        draw.line(
            [(pad_x + spine_w, pad_y), (pad_x + spine_w, pad_y + book_h)],
            fill=(165, 180, 252, 255),
            width=max(2, int(size * 0.012)),
        )

        line_x1 = pad_x + spine_w + int(book_w * 0.14)
        line_x2 = pad_x + book_w - int(book_w * 0.14)
        line_h = max(4, int(size * 0.032))
        y1 = pad_y + int(book_h * 0.28)
        y2 = pad_y + int(book_h * 0.42)
        draw.rounded_rectangle([line_x1, y1, line_x2, y1 + line_h], radius=line_h // 2, fill=(79, 70, 229, 255))
        draw.rounded_rectangle(
            [line_x1, y2, line_x1 + int((line_x2 - line_x1) * 0.68), y2 + line_h],
            radius=line_h // 2,
            fill=(129, 140, 248, 255),
        )

        scan_y = pad_y + int(book_h * 0.68)
        scan_h = max(4, int(size * 0.028))
        draw.rounded_rectangle(
            [pad_x - int(size * 0.04), scan_y, pad_x + book_w + int(size * 0.04), scan_y + scan_h],
            radius=scan_h // 2,
            fill=(16, 185, 129, 255),
        )

        img.convert("RGB").save(STATIC_DIR / name, format="PNG")


def _fallback_google_books_url(title, author=""):
    if google_books_search_url is not None:
        return google_books_search_url(title, author)
    q = " ".join(part.strip() for part in (title, author) if part and part.strip())
    return f"https://books.google.com/books?q={quote_plus(q)}" if q else "https://books.google.com/"


def _safe_http_url(url):
    u = str(url or "").strip()
    return u if u.startswith(("https://", "http://")) else ""


def _enrich_result_item(item):
    b = dict(item.get("book") or {})
    b["source"] = b.get("source") or "CSDL nội bộ"
    b["link"] = _safe_http_url(b.get("link"))
    b["thumbnail"] = _safe_http_url(b.get("thumbnail"))
    b["google_books_url"] = _fallback_google_books_url(b.get("title", ""), b.get("author", ""))
    return {
        "book": b,
        "score": float(item.get("score", 0.0)),
        "matched_keywords": list(item.get("matched_keywords") or []),
    }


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
            "score": min(b["score"], 89.0),
            "matched_keywords": [],
        })
    return items


def check_env():
    warns = []
    if importlib.util.find_spec("doctr") is None:
        warns.append('Chưa cài docTR. Chạy: pip install "python-doctr[torch]"')
    if importlib.util.find_spec("torch") is None:
        warns.append("Chưa cài PyTorch cho docTR. Chạy: pip install torch torchvision")
    return warns


ENV_WARNINGS = check_env()
try:
    bco.extract_keywords("khởi động", k=1)
except Exception as e:
    ENV_WARNINGS.append(f"underthesea chưa dùng được: {e}")

ensure_pwa_icons()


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


def _fuzzy_word_hit(word, words, threshold=82):
    if word in words:
        return True
    if len(word) < 3:
        return False
    try:
        from rapidfuzz import fuzz
        return any(fuzz.ratio(word, w) >= threshold for w in words if abs(len(w) - len(word)) <= 2)
    except ImportError:
        from difflib import SequenceMatcher
        return any(SequenceMatcher(None, word, w).ratio() * 100 >= threshold for w in words if abs(len(w) - len(word)) <= 2)


def really_on_cover(book, text):
    """Chỉ nhận sách nếu tên sách hoặc tên tác giả thực sự xuất hiện trong chữ OCR (cho phép sai 1 ký tự)."""
    words = plain(text).split()
    title = plain(book.get("title", "").split(":")[0]).split()
    author = " ".join(plain(book.get("author", "")).split())
    title_hit = bool(title) and sum(_fuzzy_word_hit(w, words) for w in title) / len(title) >= 0.6
    author_hit = len(author.split()) >= 2 and f" {author} " in f" {' '.join(words)} "
    return "title" if title_hit else "author" if author_hit else None


def search_pass(text, min_score):
    """Từ khóa = cụm danh từ (underthesea) + từng dòng chữ trên bìa."""
    nouns = bco.extract_keywords(text, k=12)
    lines = [l for l in text.splitlines() if 2 <= len(l.split()) <= 7]
    kws = clean_keywords(nouns + lines)
    res = bco.search_books(kws, raw_text=text, books=BOOKS, top_k=20, min_score=min_score)
    kept = []
    for r in res:
        hit = really_on_cover(r["book"], text)
        if hit == "author":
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
    return bco.extract_text_with_confidence(img, smart_retry=False, enhance=True)


def recognize(img, fast, min_score):
    t0 = time.perf_counter()
    r1 = bco.extract_text_with_confidence(img, smart_retry=False)
    text, conf = r1["text"], r1["confidence"]
    t_ocr = time.perf_counter() - t0
    if fast and not text.strip():
        return None
    t1 = time.perf_counter()
    kws, res = search_pass(text, min_score)
    if not fast and (not res or res[0]["score"] < 85):
        t2 = time.perf_counter()
        r2 = ocr_boost(img)
        t_ocr += time.perf_counter() - t2
        if r2["text"].strip():
            text = merge_lines(text, r2["text"])
            conf = max(conf, r2["confidence"])
            kws, res = search_pass(text, min_score)
    if not text.strip():
        return None
    if res:
        top = res[0]["score"]
        res = [res[0]] + [
            r for r in res[1:]
            if r["score"] >= max(min_score, top - 15) and r["matched_keywords"]
        ]
    if not res or res[0]["score"] < 80:
        online = online_fallback(text, min_score=min_score, from_ocr=True, keywords=kws, ocr_text=text)
        seen = {bco.normalize(x["book"]["title"]) for x in res}
        res = res + [x for x in online if bco.normalize(x["book"]["title"]) not in seen]
        res.sort(key=lambda x: x["score"], reverse=True)
    return {
        "text": text,
        "conf": conf,
        "keywords": kws,
        "results": [_enrich_result_item(r) for r in res[:3]],
        "t_ocr": round(t_ocr, 2),
        "t_search": round(time.perf_counter() - t1, 2),
    }


app = FastAPI(title="BookScan - Nhận diện sách từ ảnh bìa")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/manifest.webmanifest")
async def manifest():
    return FileResponse(
        STATIC_DIR / "manifest.webmanifest",
        media_type="application/manifest+json",
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/sw.js")
async def service_worker():
    return FileResponse(
        STATIC_DIR / "sw.js",
        media_type="application/javascript",
        headers={"Cache-Control": "no-cache", "Service-Worker-Allowed": "/"},
    )


@app.get("/favicon.ico")
async def favicon():
    icon_path = STATIC_DIR / "icon-192.png"
    if icon_path.is_file():
        return FileResponse(icon_path, media_type="image/png")
    return Response(status_code=204)


@app.get("/api/health")
async def health():
    return {"status": "ok", "books_count": len(BOOKS), "warnings": ENV_WARNINGS}


@app.get("/api/books")
async def get_books():
    return {"total": len(BOOKS), "books": BOOKS}


@app.get("/api/search")
async def api_search(q: str = Query("", max_length=200)):
    if not q or not q.strip():
        return {"query": "", "results": []}
    results = bco.search_by_query(q, books=BOOKS, top_k=5)
    if not results or results[0]["score"] < 80:
        online = online_fallback(q, from_ocr=False)
        seen = {bco.normalize(x["book"]["title"]) for x in results}
        results = sorted(
            results + [x for x in online if bco.normalize(x["book"]["title"]) not in seen],
            key=lambda x: x["score"],
            reverse=True,
        )[:5]
    return {"query": q.strip(), "results": [_enrich_result_item(r) for r in results]}


@app.post("/api/scan")
async def api_scan(
    file: UploadFile = File(...),
    fast: bool = Form(False),
    min_score: int = Form(70),
):
    min_score = max(40, min(95, int(min_score)))
    raw_bytes = await file.read()
    if not raw_bytes:
        return JSONResponse({"error": "File ảnh rỗng."}, status_code=400)

    try:
        with Image.open(io.BytesIO(raw_bytes)) as pil_img:
            img = ImageOps.exif_transpose(pil_img).convert("RGB")
            if max(img.size) > 1280:
                img.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
    except Exception:
        return JSONResponse({"error": "Không đọc được file ảnh. Vui lòng chọn ảnh JPG/PNG hợp lệ."}, status_code=400)

    try:
        result = recognize(img, fast=fast, min_score=min_score)
    except Exception as e:
        traceback.print_exc()
        return JSONResponse({"error": f"Có lỗi khi xử lý ảnh: {e}"}, status_code=500)

    if result is None:
        return {
            "empty_text": True,
            "books_count": len(BOOKS),
            "results": [],
            "keywords": [],
            "text": "",
        }

    result["empty_text"] = False
    result["books_count"] = len(BOOKS)
    return result


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)
