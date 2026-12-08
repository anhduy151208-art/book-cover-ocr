# -*- coding: utf-8 -*-
"""
search_module.py

Module truy vấn tìm kiếm sách từ từ khóa OCR và dữ liệu mẫu, để ghép vào App.
Hỗ trợ khớp có dấu, không dấu (phòng trường hợp Tesseract nhận nhầm dấu thanh)
và khớp mờ (fuzzy matching) với chuỗi OCR nhiều dòng.

Cách dùng:
    from search_module import search_books, search_by_query
    results = search_books(["dale carnegie", "đắc nhân tâm"], top_k=5)
    results = search_by_query("đắc nhân tâm", top_k=5)
"""

import json
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

try:
    from rapidfuzz import fuzz as _rapidfuzz
except ImportError:
    _rapidfuzz = None

DEFAULT_BOOKS_PATH = Path(__file__).with_name("books_sample.json")


def normalize(text):
    """Chuẩn hóa chữ thường, NFC, '&' -> 'và', bỏ dấu câu và khoảng trắng thừa."""
    s = unicodedata.normalize("NFC", str(text)).lower()
    s = s.replace("&", " và ").replace("_", " ")
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def strip_accents(text):
    """Bỏ dấu tiếng Việt để đối chiếu khi OCR bị mất hoặc sai dấu."""
    s = normalize(text).replace("đ", "d")
    decomposed = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def _similarity(a, b):
    """Tính độ tương đồng 0..100 giữa hai chuỗi đã chuẩn hóa."""
    if not a or not b:
        return 0.0
    if a == b:
        return 100.0
    if _rapidfuzz is not None:
        return float(_rapidfuzz.WRatio(a, b))
    return round(SequenceMatcher(None, a, b).ratio() * 100.0, 2)


def _match_phrase_against_field(phrase_norm, phrase_ascii, field_norm, field_ascii):
    """Chấm điểm khớp một cụm từ khóa với một trường thông tin của sách."""
    if not phrase_norm or not field_norm:
        return 0.0

    # Khớp nguyên cụm hoặc chứa trực tiếp (có dấu)
    if phrase_norm == field_norm:
        return 100.0
    if len(phrase_norm) >= 3 and (
        f" {phrase_norm} " in f" {field_norm} "
        or f" {field_norm} " in f" {phrase_norm} "
    ):
        return 96.0

    # Khớp không dấu (phòng OCR sai dấu)
    if phrase_ascii == field_ascii:
        return 94.0
    if len(phrase_ascii) >= 3 and (
        f" {phrase_ascii} " in f" {field_ascii} "
        or f" {field_ascii} " in f" {phrase_ascii} "
    ):
        return 90.0

    # Khớp mờ: lấy trung bình có trọng số giữa bản có dấu và không dấu
    sim_accented = _similarity(phrase_norm, field_norm)
    sim_ascii = _similarity(phrase_ascii, field_ascii)
    return round(max(sim_accented, sim_ascii * 0.95), 2)


def _book_fields(book):
    """Trích các trường tìm kiếm kèm trọng số của một cuốn sách."""
    fields = [
        (book.get("title", ""), 1.0),
        (book.get("subtitle", ""), 0.92),
        (book.get("author", ""), 0.88),
    ]
    for kw in book.get("keywords", []):
        fields.append((kw, 0.96))

    prepared = []
    for raw_val, weight in fields:
        norm_val = normalize(raw_val)
        if norm_val:
            prepared.append((norm_val, strip_accents(norm_val), weight))
    return prepared


def load_books(data_path=None):
    """Đọc danh sách sách mẫu từ file JSON."""
    path = Path(data_path) if data_path else DEFAULT_BOOKS_PATH
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _score_book(book, keyword_pairs, raw_text_norm, raw_text_ascii):
    """Tính điểm khớp tổng hợp (0..100) của một cuốn sách theo danh sách từ khóa và raw_text."""
    fields = _book_fields(book)
    if not fields:
        return 0.0, []

    kw_scores = []
    matched_keywords = []
    for kw_orig, kw_norm, kw_ascii in keyword_pairs:
        best_kw_score = 0.0
        for field_norm, field_ascii, weight in fields:
            raw_score = _match_phrase_against_field(
                kw_norm, kw_ascii, field_norm, field_ascii
            )
            weighted = raw_score * weight
            if weighted > best_kw_score:
                best_kw_score = weighted
        if best_kw_score >= 55.0:
            matched_keywords.append(kw_orig)
        kw_scores.append(best_kw_score)

    # Điểm từ các từ khóa: ưu tiên từ khóa khớp tốt nhất + thưởng khi nhiều từ khóa cùng khớp
    if kw_scores:
        kw_scores_sorted = sorted(kw_scores, reverse=True)
        top_avg = sum(kw_scores_sorted[:3]) / min(len(kw_scores_sorted), 3)
        coverage_bonus = min(len(matched_keywords), 4) * 3.5
        keyword_total = min(100.0, top_avg + coverage_bonus)
    else:
        keyword_total = 0.0

    # Khớp thêm với toàn bộ raw_text (xử lý tiêu đề bị xuống nhiều dòng như "ĐẮC\nNHÂN\nTÂM")
    title_norm = normalize(book.get("title", ""))
    title_ascii = strip_accents(title_norm)
    raw_bonus_score = 0.0
    if raw_text_norm and title_norm:
        if title_norm in raw_text_norm:
            raw_bonus_score = 100.0
        elif title_ascii and title_ascii in raw_text_ascii:
            raw_bonus_score = 94.0
        else:
            raw_bonus_score = _match_phrase_against_field(
                title_norm, title_ascii, raw_text_norm, raw_text_ascii
            )

    if kw_scores and raw_text_norm:
        final_score = max(keyword_total, 0.55 * keyword_total + 0.45 * raw_bonus_score)
    elif raw_text_norm:
        final_score = raw_bonus_score
    else:
        final_score = keyword_total

    return round(min(final_score, 100.0), 2), matched_keywords


def search_books(keywords, raw_text="", books=None, top_k=5, min_score=40.0):
    """Truy vấn danh sách sách phù hợp nhất từ danh sách từ khóa OCR."""
    if books is None:
        books = load_books()

    keyword_pairs = []
    for kw in keywords or []:
        kw_norm = normalize(kw)
        if kw_norm:
            keyword_pairs.append((kw, kw_norm, strip_accents(kw_norm)))

    raw_text_norm = normalize(raw_text) if raw_text else ""
    raw_text_ascii = strip_accents(raw_text_norm) if raw_text_norm else ""

    if not keyword_pairs and not raw_text_norm:
        return []

    scored = []
    for book in books:
        score, matched = _score_book(book, keyword_pairs, raw_text_norm, raw_text_ascii)
        if score >= min_score:
            scored.append(
                {
                    "book": book,
                    "score": score,
                    "matched_keywords": matched,
                }
            )

    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:top_k]


def search_by_query(query, books=None, top_k=5, min_score=40.0):
    """Tìm kiếm trực tiếp theo chuỗi truy vấn người dùng nhập."""
    query_norm = normalize(query)
    if not query_norm:
        return []
    tokens = [t for t in query_norm.split() if len(t) >= 2]
    keywords = [query_norm] + [t for t in tokens if t != query_norm]
    return search_books(
        keywords=keywords,
        raw_text=query_norm,
        books=books,
        top_k=top_k,
        min_score=min_score,
    )


if __name__ == "__main__":
    demo_keywords = ["dale carnegie", "đắc", "nhân", "tâm"]
    demo_raw = "DALE CARNEGIE\nĐẮC\nNHÂN\nTÂM"
    for hit in search_books(demo_keywords, raw_text=demo_raw, top_k=3):
        print(hit["score"], "-", hit["book"]["title"], "| matched:", hit["matched_keywords"])
