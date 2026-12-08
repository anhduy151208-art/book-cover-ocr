"""
book_lookup.py - Tra cứu sách online qua Google Books API (và Open Library dự phòng).

Nguồn dữ liệu (miễn phí):
  1. Google Books API   (ưu tiên, có link sách, ảnh bìa, dữ liệu tiếng Việt khá tốt)
  2. Open Library API   (dự phòng khi Google Books không có hoặc lỗi)

Cách dùng nhanh:
    from book_lookup import build_query, build_query_candidates, search_online_books
    query = build_query(ocr_text)
    results = search_online_books(query, ocr_text=ocr_text)
    # results = [{"title":..., "author":..., "publisher":..., "year":...,
    #             "isbn":..., "link":..., "thumbnail":..., "source":..., "score":...}]
"""

import json
import os
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Sequence
from urllib.parse import quote_plus

import requests
from rapidfuzz import fuzz

# Dùng chung 1 Session: giữ kết nối TLS, các lần tra cứu sau nhanh hơn rõ rệt.
_session = requests.Session()
_session.headers.update({"User-Agent": "BookScan/1.0 (book cover OCR)"})

GOOGLE_BOOKS_URL = "https://www.googleapis.com/books/v1/volumes"
OPEN_LIBRARY_URL = "https://openlibrary.org/search.json"
TIMEOUT = (3, 5)  # (kết nối, đọc) giây
CACHE_TTL = 60 * 60  # 1 giờ
CACHE_MAX = 256
MAX_WORKERS = 4

# Nếu có API key thì đặt biến môi trường GOOGLE_BOOKS_API_KEY trên Render
# (không bắt buộc, nhưng có key sẽ ít bị giới hạn lượt gọi hơn).
GOOGLE_API_KEY = os.environ.get("GOOGLE_BOOKS_API_KEY")

_cache: Dict[str, tuple] = {}
_google_cooldown_until: float = 0.0

# Từ/cụm hay in trên bìa nhưng không giúp ích khi tìm tên sách trên Google Books
_COVER_NOISE = {
    "nha xuat ban", "nxb", "tai ban", "lan thu", "best seller", "bestseller",
    "first news", "alphabooks", "nha nam", "kim dong", "phuong nam",
    "ban dich", "dich gia", "tac gia", "tong hop", "new edition",
    "cuon sach", "thanh cong", "gia bia", "isbn",
}


# --------------------------------------------------------------------------
# Tiện ích xử lý chuỗi
# --------------------------------------------------------------------------
def _strip_accents(text: str) -> str:
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return text.replace("đ", "d").replace("Đ", "D")


def _norm(text: str) -> str:
    """Chữ thường, bỏ dấu, bỏ ký tự lạ - dùng để so khớp mờ."""
    text = _strip_accents(text or "").lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _to_https(url: str) -> str:
    if not url:
        return ""
    if url.startswith("http://"):
        return "https://" + url[len("http://"):]
    return url


def _is_noise_line(line: str) -> bool:
    n = _norm(line)
    if not n or len(n) < 3 or n.isdigit():
        return True
    return any(noise in n for noise in _COVER_NOISE) and len(n.split()) <= 5


def google_books_search_url(title: str, author: str = "", isbn: str = "") -> str:
    """URL Google Books: có ISBN thì mở thẳng cuốn sách, không thì tìm theo tên + tác giả."""
    digits = re.sub(r"[^0-9Xx]", "", isbn or "")
    if len(digits) in (10, 13):
        return f"https://books.google.com/books?vid=ISBN{digits}"
    q = " ".join(part.strip() for part in (title, author) if part and part.strip())
    if not q:
        return "https://books.google.com/"
    return f"https://books.google.com/books?q={quote_plus(q)}"


def _clean_ocr_lines(ocr_text: str) -> List[str]:
    lines: List[str] = []
    seen = set()
    for raw in (ocr_text or "").splitlines():
        line = re.sub(r"[^\w\s\-:']", " ", raw, flags=re.UNICODE)
        line = re.sub(r"\s+", " ", line).strip()
        letters = sum(c.isalpha() for c in line)
        if letters < 3 or letters / max(len(line), 1) <= 0.55:
            continue
        key = _norm(line)
        if not key or key in seen:
            continue
        seen.add(key)
        lines.append(line)
    return lines


def build_query_candidates(
    ocr_text: str,
    keywords: Optional[Sequence[str]] = None,
    max_queries: int = 3,
    max_words: int = 10,
) -> List[str]:
    """
    Tạo danh sách câu truy vấn ứng viên từ văn bản OCR + từ khóa,
    ưu tiên các dòng sạch giống tên sách/tác giả và loại bỏ từ nhiễu trên bìa.
    """
    lines = _clean_ocr_lines(ocr_text)
    useful = [ln for ln in lines if not _is_noise_line(ln)] or lines

    candidates: List[str] = []
    seen = set()

    def _add(words: List[str]):
        q = " ".join(words[:max_words]).strip()
        key = _norm(q)
        if len(key) >= 3 and key not in seen:
            seen.add(key)
            candidates.append(q)

    # 1) Dòng giống tên sách (2-7 từ) + dòng dài tiếp theo
    title_like = [ln for ln in useful if 2 <= len(ln.split()) <= 7]
    ranked_lines = title_like + [ln for ln in sorted(useful, key=len, reverse=True) if ln not in title_like]
    if ranked_lines:
        _add(" ".join(ranked_lines[:2]).split())

    # 2) Từ khóa sạch (vd từ underthesea) nếu có
    if keywords:
        kw_words = " ".join(str(k).strip() for k in keywords[:4] if str(k).strip()).split()
        _add(kw_words[:7])

    # 3) Truy vấn ngắn gọn hơn từ dòng nổi bật nhất (tránh nhiễu do ghép nhiều dòng)
    if useful:
        top_line = max(title_like or useful, key=len)
        _add(top_line.split()[:6])

    return candidates[:max_queries]


def build_query(ocr_text: str, max_lines: int = 2, max_words: int = 10) -> str:
    """
    Chuyển văn bản OCR (thường nhiễu) thành câu truy vấn gọn cho Google Books.
    """
    lines = _clean_ocr_lines(ocr_text)
    useful = [ln for ln in lines if not _is_noise_line(ln)] or lines
    picked = sorted(useful, key=len, reverse=True)[:max_lines]
    words = " ".join(picked).split()[:max_words]
    return " ".join(words)


# --------------------------------------------------------------------------
# Gọi API
# --------------------------------------------------------------------------
def _search_google_books(query: str, limit: int) -> List[dict]:
    params = {
        "q": query,
        "maxResults": min(max(limit, 1), 40),
        "printType": "books",
    }
    if GOOGLE_API_KEY:
        params["key"] = GOOGLE_API_KEY

    resp = _session.get(GOOGLE_BOOKS_URL, params=params, timeout=TIMEOUT)
    resp.raise_for_status()

    results = []
    for item in resp.json().get("items", []):
        info = item.get("volumeInfo", {})
        isbn = ""
        for ident in info.get("industryIdentifiers", []):
            if ident.get("type") == "ISBN_13":
                isbn = ident.get("identifier", "")
                break
            if ident.get("type") == "ISBN_10" and not isbn:
                isbn = ident.get("identifier", "")

        title = info.get("title", "")
        if info.get("subtitle"):
            title = f"{title}: {info['subtitle']}"

        image_links = info.get("imageLinks") or {}
        thumb = _to_https(image_links.get("thumbnail") or image_links.get("smallThumbnail") or "")
        link = _to_https(
            info.get("infoLink")
            or info.get("canonicalVolumeLink")
            or info.get("previewLink")
            or ""
        )
        desc = re.sub(r"\s+", " ", info.get("description") or "").strip()
        if len(desc) > 220:
            desc = desc[:217].rsplit(" ", 1)[0] + "..."

        results.append(
            {
                "title": title,
                "author": ", ".join(info.get("authors", [])),
                "category": ", ".join((info.get("categories") or [])[:2]),
                "publisher": info.get("publisher", ""),
                "year": (info.get("publishedDate") or "")[:4],
                "isbn": isbn,
                "description": desc,
                "link": link,
                "thumbnail": thumb,
                "source": "Google Books",
            }
        )
    return results


def _search_open_library(query: str, limit: int) -> List[dict]:
    params = {
        "q": query,
        "limit": limit,
        "fields": "title,subtitle,author_name,publisher,first_publish_year,isbn,key,cover_i",
    }
    resp = _session.get(OPEN_LIBRARY_URL, params=params, timeout=TIMEOUT)
    resp.raise_for_status()

    results = []
    for doc in resp.json().get("docs", []):
        title = doc.get("title", "")
        if doc.get("subtitle"):
            title = f"{title}: {doc['subtitle']}"
        key = doc.get("key", "")
        cover_id = doc.get("cover_i")
        results.append(
            {
                "title": title,
                "author": ", ".join(doc.get("author_name", [])[:3]),
                "category": "",
                "publisher": (doc.get("publisher") or [""])[0],
                "year": str(doc.get("first_publish_year", "") or ""),
                "isbn": (doc.get("isbn") or [""])[0],
                "description": "",
                "link": f"https://openlibrary.org{key}" if key else "",
                "thumbnail": f"https://covers.openlibrary.org/b/id/{cover_id}-M.jpg" if cover_id else "",
                "source": "Open Library",
            }
        )
    return results


def _score_book(book: dict, q_norm: str, ref_norm: str) -> float:
    """Chấm điểm mức độ khớp giữa kết quả online và chữ OCR / truy vấn."""
    title_main = book["title"].split(":")[0]
    title_norm = _norm(title_main)
    author_norm = _norm(book.get("author", ""))
    book_text = _norm(f"{book['title']} {book.get('author', '')}")

    q_set = fuzz.token_set_ratio(q_norm, book_text)
    ref_title_set = fuzz.token_set_ratio(title_norm, ref_norm) if title_norm else 0.0
    ref_partial = fuzz.partial_ratio(title_norm, ref_norm) if len(title_norm) >= 5 else ref_title_set

    score = 0.55 * q_set + 0.30 * ref_title_set + 0.15 * ref_partial

    if author_norm and len(author_norm) >= 4:
        if fuzz.token_set_ratio(author_norm, ref_norm) >= 80:
            score += 8.0

    # Tránh sách 1 từ quá ngắn ăn điểm cao khi truy vấn có nhiều từ khác
    if len(title_norm.split()) == 1 and len(q_norm.split()) >= 2 and title_norm != q_norm:
        score = min(score, 62.0)

    return round(min(score, 100.0), 1)


def _fetch_one(source: str, query: str, limit: int) -> Optional[List[dict]]:
    """Gọi 1 nguồn cho 1 truy vấn. Trả về None nếu lỗi mạng (khác với [] = không có kết quả)."""
    global _google_cooldown_until
    try:
        if source == "google":
            return _search_google_books(query, limit)
        return _search_open_library(query, limit)
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else None
        if source == "google" and status == 429:
            _google_cooldown_until = time.time() + 60
        print(f"[book_lookup] {source} lỗi: {exc}")
    except requests.RequestException as exc:
        print(f"[book_lookup] {source} lỗi: {exc}")
    return None


def _gather(source: str, queries: Sequence[str], limit: int):
    """Chạy song song các truy vấn trên 1 nguồn. Trả về ([(query, book)], số_lần_lỗi)."""
    if len(queries) == 1:
        outs = [_fetch_one(source, queries[0], limit)]
    else:
        with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(queries))) as pool:
            outs = list(pool.map(lambda q: _fetch_one(source, q, limit), queries))
    pairs, failures = [], 0
    for q, books in zip(queries, outs):
        if books is None:
            failures += 1
            continue
        pairs.extend((q, b) for b in books)
    return pairs, failures


def _cache_put(key: str, value: List[dict]) -> None:
    if len(_cache) >= CACHE_MAX:
        _cache.pop(next(iter(_cache)), None)  # bỏ mục cũ nhất
    _cache[key] = (time.time(), value)


# --------------------------------------------------------------------------
# Hàm chính
# --------------------------------------------------------------------------
def search_online_books(
    query: str,
    max_results: int = 5,
    min_score: int = 40,
    ocr_text: str = "",
    queries: Optional[Sequence[str]] = None,
) -> List[dict]:
    """
    Tìm sách online: Google Books trước, chỉ gọi Open Library khi Google chưa cho kết quả đủ tốt.
    Các truy vấn ứng viên được gọi SONG SONG. Chỉ trả về kết quả có score >= min_score
    (không còn "vớt" kết quả điểm thấp để tránh hiện sách không liên quan).
    Không bao giờ raise lỗi mạng: lỗi thì trả về [] và KHÔNG cache kết quả rỗng đó.
    """
    candidate_queries: List[str] = []
    seen_q = set()
    for q in ([query] + list(queries or [])):
        q = (q or "").strip()
        nq = _norm(q)  # "SỐ ĐỎ X" và "Số Đỏ X" là cùng 1 truy vấn, không gọi mạng 2 lần
        if len(q) >= 3 and nq not in seen_q:
            seen_q.add(nq)
            candidate_queries.append(q)
    candidate_queries = candidate_queries[:3]
    if not candidate_queries:
        return []

    ref_norm = _norm(ocr_text or candidate_queries[0])
    cache_key = f"{_norm(candidate_queries[0])}|{ref_norm[:80]}|{min_score}"
    cached = _cache.get(cache_key)
    if cached and time.time() - cached[0] < CACHE_TTL:
        return cached[1][:max_results]

    seen = set()
    scored_all: List[dict] = []
    attempts = failures = 0
    good_enough = max(min_score, 65)

    for source in ("google", "openlibrary"):
        if source == "google" and time.time() < _google_cooldown_until:
            continue
        pairs, failed = _gather(source, candidate_queries, max_results * 2)
        attempts += len(candidate_queries)
        failures += failed
        for q, book in pairs:
            if not book["title"]:
                continue
            key = _norm(f"{book['title']} {book.get('author', '')}")
            if key in seen:
                continue
            seen.add(key)
            book["score"] = _score_book(book, _norm(q), ref_norm)
            if not book.get("link"):
                book["link"] = google_books_search_url(book["title"], book.get("author", ""))
            scored_all.append(book)
        if max((b["score"] for b in scored_all), default=0.0) >= good_enough:
            break

    scored_all.sort(key=lambda b: b["score"], reverse=True)
    ranked = [b for b in scored_all if b["score"] >= min_score]

    # Lỗi mạng toàn bộ thì không cache, để lần quét sau thử lại thay vì "nhớ" kết quả rỗng 1 giờ.
    if not (attempts and failures >= attempts and not ranked):
        _cache_put(cache_key, ranked)
    return ranked[:max_results]


# --------------------------------------------------------------------------
# (Tuỳ chọn) Lưu sách tìm được vào books.json để dữ liệu lớn dần
# --------------------------------------------------------------------------
def save_to_books_json(books: List[dict], path: str = "books.json") -> int:
    """
    Thêm sách mới vào books.json, bỏ qua sách đã có (so theo tiêu đề đã chuẩn hóa).
    Trả về số sách thực sự được thêm.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        data = []

    container = data["books"] if isinstance(data, dict) and "books" in data else data
    existing = {_norm(str(b.get("title", ""))) for b in container if isinstance(b, dict)}

    added = 0
    for b in books:
        key = _norm(b["title"])
        if not key or key in existing:
            continue
        entry = {
            "title": b["title"],
            "author": b.get("author", ""),
            "publisher": b.get("publisher", ""),
            "year": b.get("year", ""),
        }
        container.append(entry)
        existing.add(key)
        added += 1

    if added:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    return added


if __name__ == "__main__":
    for r in search_online_books("Nhà giả kim Paulo Coelho"):
        print(f"{r['score']:>5}  {r['title']} - {r['author']} ({r['year']}) [{r['source']}] -> {r['link']}")
