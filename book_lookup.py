"""
book_lookup.py - Tra cứu sách online làm fallback khi books.json không có kết quả.

Nguồn dữ liệu (miễn phí):
  1. Google Books API   (ưu tiên, dữ liệu tiếng Việt khá tốt)
  2. Open Library API   (dự phòng)

Cách dùng nhanh:
    from book_lookup import build_query, search_online_books
    query = build_query(ocr_text)
    results = search_online_books(query)
    # results = [{"title":..., "author":..., "publisher":..., "year":..., "isbn":..., "source":..., "score":...}]
"""

import json
import os
import re
import time
import unicodedata
from typing import Dict, List, Optional

import requests
from rapidfuzz import fuzz

GOOGLE_BOOKS_URL = "https://www.googleapis.com/books/v1/volumes"
OPEN_LIBRARY_URL = "https://openlibrary.org/search.json"
TIMEOUT = 6  # giây
CACHE_TTL = 60 * 60  # 1 giờ

# Nếu có API key thì đặt biến môi trường GOOGLE_BOOKS_API_KEY trên Render
# (không bắt buộc, nhưng có key sẽ ít bị giới hạn lượt gọi hơn).
GOOGLE_API_KEY = os.environ.get("GOOGLE_BOOKS_API_KEY")

_cache: Dict[str, tuple] = {}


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


def build_query(ocr_text: str, max_lines: int = 2, max_words: int = 10) -> str:
    """
    Chuyển văn bản OCR (thường nhiễu) thành câu truy vấn gọn.
    Lấy vài dòng dài nhất có nhiều chữ cái, vì tiêu đề thường là dòng nổi bật.
    """
    lines = []
    for line in (ocr_text or "").splitlines():
        line = re.sub(r"[^\w\s\-:']", " ", line, flags=re.UNICODE)
        line = re.sub(r"\s+", " ", line).strip()
        letters = sum(c.isalpha() for c in line)
        if letters >= 4 and letters / max(len(line), 1) > 0.6:
            lines.append(line)

    lines = sorted(lines, key=len, reverse=True)[:max_lines]
    words = " ".join(lines).split()[:max_words]
    return " ".join(words)


# --------------------------------------------------------------------------
# Gọi API
# --------------------------------------------------------------------------
def _search_google_books(query: str, limit: int) -> List[dict]:
    params = {
        "q": query,
        "maxResults": limit,
        "printType": "books",
    }
    if GOOGLE_API_KEY:
        params["key"] = GOOGLE_API_KEY

    resp = requests.get(GOOGLE_BOOKS_URL, params=params, timeout=TIMEOUT)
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

        results.append(
            {
                "title": title,
                "author": ", ".join(info.get("authors", [])),
                "publisher": info.get("publisher", ""),
                "year": (info.get("publishedDate") or "")[:4],
                "isbn": isbn,
                "link": info.get("infoLink", ""),
                "source": "Google Books",
            }
        )
    return results


def _search_open_library(query: str, limit: int) -> List[dict]:
    params = {
        "q": query,
        "limit": limit,
        "fields": "title,subtitle,author_name,publisher,first_publish_year,isbn,key",
    }
    resp = requests.get(OPEN_LIBRARY_URL, params=params, timeout=TIMEOUT)
    resp.raise_for_status()

    results = []
    for doc in resp.json().get("docs", []):
        title = doc.get("title", "")
        if doc.get("subtitle"):
            title = f"{title}: {doc['subtitle']}"
        key = doc.get("key", "")
        results.append(
            {
                "title": title,
                "author": ", ".join(doc.get("author_name", [])[:3]),
                "publisher": (doc.get("publisher") or [""])[0],
                "year": str(doc.get("first_publish_year", "") or ""),
                "isbn": (doc.get("isbn") or [""])[0],
                "link": f"https://openlibrary.org{key}" if key else "",
                "source": "Open Library",
            }
        )
    return results


# --------------------------------------------------------------------------
# Hàm chính
# --------------------------------------------------------------------------
def search_online_books(
    query: str,
    max_results: int = 5,
    min_score: int = 40,
) -> List[dict]:
    """
    Tìm sách online. Trả về danh sách đã xếp theo độ giống (score 0-100).
    Không bao giờ raise lỗi mạng: nếu cả 2 nguồn lỗi thì trả về [].
    """
    query = (query or "").strip()
    if len(query) < 3:
        return []

    cache_key = _norm(query)
    cached = _cache.get(cache_key)
    if cached and time.time() - cached[0] < CACHE_TTL:
        return cached[1][:max_results]

    raw: List[dict] = []
    for fetch in (_search_google_books, _search_open_library):
        try:
            raw.extend(fetch(query, max_results * 2))
        except requests.RequestException as exc:
            print(f"[book_lookup] {fetch.__name__} lỗi: {exc}")
        if len(raw) >= max_results:  # Google Books đủ kết quả thì khỏi gọi nguồn 2
            break

    q_norm = _norm(query)
    seen = set()
    ranked = []
    for book in raw:
        if not book["title"]:
            continue
        text = _norm(f"{book['title']} {book['author']}")
        if text in seen:
            continue
        seen.add(text)
        book["score"] = round(fuzz.token_set_ratio(q_norm, text), 1)
        if book["score"] >= min_score:
            ranked.append(book)

    ranked.sort(key=lambda b: b["score"], reverse=True)
    _cache[cache_key] = (time.time(), ranked)
    return ranked[:max_results]


# --------------------------------------------------------------------------
# (Tuỳ chọn) Lưu sách tìm được vào books.json để dữ liệu lớn dần
# --------------------------------------------------------------------------
def save_to_books_json(books: List[dict], path: str = "books.json") -> int:
    """
    Thêm sách mới vào books.json, bỏ qua sách đã có (so theo tiêu đề đã chuẩn hóa).
    Trả về số sách thực sự được thêm.

    LƯU Ý: đổi tên khóa trong dict `entry` bên dưới cho khớp với cấu trúc
    books.json hiện tại của bạn. Trên Render bản free, ổ đĩa bị xóa mỗi lần
    deploy/restart, nên dữ liệu thêm lúc chạy sẽ không được giữ lại lâu dài.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        data = []

    # Hỗ trợ cả dạng list và dạng {"books": [...]}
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
        print(f"{r['score']:>5}  {r['title']} - {r['author']} ({r['year']}) [{r['source']}]")
