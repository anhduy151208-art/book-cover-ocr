# -*- coding: utf-8 -*-
"""
pipeline.py

Luồng xử lý hoàn chỉnh cho App:
    Ảnh bìa -> OCR (Tesseract) -> Keyword Extractor (underthesea) -> Tìm kiếm sách

Cách dùng:
    from pipeline import process_book_cover
    output = process_book_cover("bia_sach.jpg")
    print(output["keywords"])
    print(output["results"])
"""

import time

from keyword_module import extract_keywords
from ocr_module import extract_text_with_confidence
from search_module import load_books, search_books


def process_book_cover(
    image_input,
    top_k=5,
    k_keywords=5,
    min_score=40.0,
    books=None,
    ocr_fn=None,
    keyword_fn=None,
    **ocr_kwargs,
):
    """Chạy trọn luồng Ảnh bìa -> OCR -> Keyword Extractor -> Truy vấn tìm kiếm sách."""
    run_ocr = ocr_fn or extract_text_with_confidence
    run_keywords = keyword_fn or extract_keywords

    t0 = time.perf_counter()
    ocr_raw = run_ocr(image_input, **ocr_kwargs)
    if isinstance(ocr_raw, dict):
        ocr_text = ocr_raw.get("text", "")
        ocr_confidence = ocr_raw.get("confidence")
    else:
        ocr_text = str(ocr_raw or "")
        ocr_confidence = None
    t1 = time.perf_counter()

    if not ocr_text or not ocr_text.strip():
        return {
            "ocr_text": "",
            "ocr_confidence": ocr_confidence,
            "keywords": [],
            "results": [],
            "timing_ms": {
                "ocr": round((t1 - t0) * 1000, 2),
                "keywords": 0.0,
                "search": 0.0,
                "total": round((t1 - t0) * 1000, 2),
            },
        }

    keywords = run_keywords(ocr_text, k=k_keywords)
    t2 = time.perf_counter()

    book_list = books if books is not None else load_books()
    results = search_books(
        keywords=keywords,
        raw_text=ocr_text,
        books=book_list,
        top_k=top_k,
        min_score=min_score,
    )
    t3 = time.perf_counter()

    return {
        "ocr_text": ocr_text,
        "ocr_confidence": ocr_confidence,
        "keywords": keywords,
        "results": results,
        "timing_ms": {
            "ocr": round((t1 - t0) * 1000, 2),
            "keywords": round((t2 - t1) * 1000, 2),
            "search": round((t3 - t2) * 1000, 2),
            "total": round((t3 - t0) * 1000, 2),
        },
    }


if __name__ == "__main__":
    import json
    import sys

    if len(sys.argv) > 1:
        res = process_book_cover(sys.argv[1])
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print("Cách chạy demo: python pipeline.py <duong_dan_anh_bia_sach>")
