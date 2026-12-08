# -*- coding: utf-8 -*-
"""
book_cover_ocr.py

Bản gộp 1 file duy nhất (All-in-One), bao gồm trọn luồng:
    Ảnh bìa ─▶ docTR OCR (PyTorch) ─▶ Keyword Extractor (underthesea) ─▶ Search sách

Cài đặt:
    pip install "python-doctr[torch]" pillow opencv-python-headless numpy underthesea rapidfuzz

Cách dùng:
    1) Import trong Python:
        from book_cover_ocr import process_book_cover, extract_text, search_books
        res = process_book_cover("bia_sach.jpg")
        print(res["keywords"], res["results"])

    2) Quét nhanh 1 ảnh qua dòng lệnh:
        python book_cover_ocr.py "bia_sach.jpg"

    3) Bật Backend HTTP API (/health, /books, /search, /scan):
        python book_cover_ocr.py --serve --host 0.0.0.0 --port 8000
"""

import argparse
import base64
import hashlib
import io
import json
import os
import re
import shutil
import threading
import time
import unicodedata
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from email.parser import BytesParser
from email.policy import default as email_policy
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
from PIL import Image, ImageOps

try:
    from rapidfuzz import fuzz as _rapidfuzz
except ImportError:
    _rapidfuzz = None

# ==============================================================================
# 1. CẤU HÌNH & DỮ LIỆU SÁCH MẪU
# ==============================================================================

DEFAULT_DET_ARCH = os.environ.get("DOCTR_DET_ARCH", "fast_base")
DEFAULT_RECO_ARCH = os.environ.get("DOCTR_RECO_ARCH", "crnn_vgg16_bn")
NOUN_TAGS = ("N", "Np", "Nc", "Ny")

SAMPLE_BOOKS = [
    {
        "id": "BK001",
        "title": "Đắc Nhân Tâm",
        "subtitle": "How to Win Friends & Influence People",
        "author": "Dale Carnegie",
        "category": "Kỹ năng sống",
        "publisher": "NXB Tổng Hợp TP.HCM",
        "year": 2021,
        "isbn": "9786043350012",
        "keywords": ["đắc nhân tâm", "dale carnegie", "how to win friends", "influence people", "giao tiếp"],
        "description": "Cuốn sách kinh điển về nghệ thuật thu phục lòng người và kỹ năng giao tiếp ứng xử.",
    },
    {
        "id": "BK002",
        "title": "Nhà Giả Kim",
        "subtitle": "The Alchemist",
        "author": "Paulo Coelho",
        "category": "Văn học",
        "publisher": "NXB Hội Nhà Văn",
        "year": 2020,
        "isbn": "9786049982453",
        "keywords": ["nhà giả kim", "paulo coelho", "the alchemist", "santiago", "hành trình"],
        "description": "Câu chuyện về chàng chăn cừu Santiago trên hành trình đi tìm kho báu và vận mệnh của mình.",
    },
    {
        "id": "BK003",
        "title": "Tuổi Trẻ Đáng Giá Bao Nhiêu",
        "subtitle": "",
        "author": "Rosie Nguyễn",
        "category": "Kỹ năng sống",
        "publisher": "NXB Hội Nhà Văn",
        "year": 2018,
        "isbn": "9786049692314",
        "keywords": ["tuổi trẻ", "đáng giá bao nhiêu", "rosie nguyễn", "phát triển bản thân"],
        "description": "Những trải nghiệm và lời khuyên dành cho người trẻ về học tập, làm việc và đi để trưởng thành.",
    },
    {
        "id": "BK004",
        "title": "Cây Cam Ngọt Của Tôi",
        "subtitle": "Meu Pé de Laranja Lima",
        "author": "José Mauro de Vasconcelos",
        "category": "Văn học",
        "publisher": "NXB Hội Nhà Văn",
        "year": 2020,
        "isbn": "9786043065626",
        "keywords": ["cây cam ngọt của tôi", "cây cam ngọt", "zeze", "vasconcelos"],
        "description": "Tiểu thuyết cảm động về tuổi thơ nhiều thiếu thốn nhưng giàu trí tưởng tượng của cậu bé Zezé.",
    },
    {
        "id": "BK005",
        "title": "Tôi Thấy Hoa Vàng Trên Cỏ Xanh",
        "subtitle": "",
        "author": "Nguyễn Nhật Ánh",
        "category": "Văn học Việt Nam",
        "publisher": "NXB Trẻ",
        "year": 2019,
        "isbn": "9786041145672",
        "keywords": ["hoa vàng trên cỏ xanh", "tôi thấy hoa vàng", "nguyễn nhật ánh", "tuổi thơ"],
        "description": "Ký ức tuổi thơ dung dị nơi làng quê Việt Nam của hai anh em Thiều và Tường.",
    },
    {
        "id": "BK006",
        "title": "Mắt Biếc",
        "subtitle": "",
        "author": "Nguyễn Nhật Ánh",
        "category": "Văn học Việt Nam",
        "publisher": "NXB Trẻ",
        "year": 2019,
        "isbn": "9786041152106",
        "keywords": ["mắt biếc", "nguyễn nhật ánh", "ngạn", "hà lan", "đo đo"],
        "description": "Chuyện tình đơn phương gắn với làng Đo Đo của Ngạn dành cho cô bạn thuở nhỏ Hà Lan.",
    },
    {
        "id": "BK007",
        "title": "Tư Duy Nhanh Và Chậm",
        "subtitle": "Thinking, Fast and Slow",
        "author": "Daniel Kahneman",
        "category": "Tâm lý học",
        "publisher": "NXB Thế Giới",
        "year": 2021,
        "isbn": "9786047791231",
        "keywords": ["tư duy nhanh và chậm", "daniel kahneman", "thinking fast and slow", "tâm lý học"],
        "description": "Khám phá hai hệ thống tư duy chi phối cách con người đánh giá và ra quyết định.",
    },
    {
        "id": "BK008",
        "title": "Sapiens: Lược Sử Loài Người",
        "subtitle": "A Brief History of Humankind",
        "author": "Yuval Noah Harari",
        "category": "Lịch sử - Khoa học",
        "publisher": "NXB Thế Giới",
        "year": 2022,
        "isbn": "9786043451986",
        "keywords": ["sapiens", "lược sử loài người", "yuval noah harari", "harari"],
        "description": "Toàn cảnh lịch sử tiến hóa của loài người từ thời kỳ đồ đá đến kỷ nguyên hiện đại.",
    },
    {
        "id": "BK009",
        "title": "Atomic Habits: Thay Đổi Tí Hon Hiệu Quả Bất Ngờ",
        "subtitle": "Atomic Habits",
        "author": "James Clear",
        "category": "Kỹ năng sống",
        "publisher": "NXB Thế Giới",
        "year": 2021,
        "isbn": "9786043228106",
        "keywords": ["atomic habits", "thay đổi tí hon", "hiệu quả bất ngờ", "james clear", "thói quen"],
        "description": "Phương pháp xây dựng thói quen tốt và loại bỏ thói quen xấu thông qua những thay đổi nhỏ mỗi ngày.",
    },
    {
        "id": "BK010",
        "title": "Clean Code: Mã Sạch Và Con Đường Trở Thành Lập Trình Viên Giỏi",
        "subtitle": "A Handbook of Agile Software Craftsmanship",
        "author": "Robert C. Martin",
        "category": "Công nghệ thông tin",
        "publisher": "NXB Khoa Học Và Kỹ Thuật",
        "year": 2020,
        "isbn": "9780132350884",
        "keywords": ["clean code", "mã sạch", "robert martin", "agile software craftsmanship", "lập trình"],
        "description": "Sách hướng dẫn các nguyên tắc viết mã nguồn dễ đọc, dễ bảo trì và tái cấu trúc phần mềm.",
    },
    {
        "id": "BK011",
        "title": "Dế Mèn Phiêu Lưu Ký",
        "subtitle": "",
        "author": "Tô Hoài",
        "category": "Văn học thiếu nhi",
        "publisher": "NXB Kim Đồng",
        "year": 2021,
        "isbn": "9786042219341",
        "keywords": ["dế mèn phiêu lưu ký", "dế mèn", "tô hoài", "văn học thiếu nhi"],
        "description": "Tác phẩm thiếu nhi kinh điển kể về hành trình trưởng thành và phiêu lưu của chú Dế Mèn.",
    },
    {
        "id": "BK012",
        "title": "Bố Già",
        "subtitle": "The Godfather",
        "author": "Mario Puzo",
        "category": "Văn học nước ngoài",
        "publisher": "NXB Văn Học",
        "year": 2019,
        "isbn": "9786049854125",
        "keywords": ["bố già", "the godfather", "mario puzo", "vito corleone"],
        "description": "Tiểu thuyết kinh điển xoay quanh gia đình mafia Corleone và ông trùm Don Vito Corleone.",
    },
]

_OCR_CACHE = OrderedDict()
_OCR_CACHE_LOCK = threading.Lock()
_OCR_CACHE_MAXSIZE = 64

_PREDICTOR_CACHE = {}
_PREDICTOR_LOAD_LOCK = threading.Lock()
_PREDICTOR_RUN_LOCK = threading.Lock()


# ==============================================================================
# 2. MODULE DOCTR OCR (PYTORCH - CHUẨN HÓA & TỐI ƯU)
# ==============================================================================


def clear_cache():
    """Xóa bộ nhớ đệm kết quả OCR."""
    with _OCR_CACHE_LOCK:
        _OCR_CACHE.clear()


def get_ocr_predictor(det_arch=None, reco_arch=None, assume_straight_pages=True):
    """Khởi tạo và cache mô hình docTR ocr_predictor (thread-safe)."""
    det = det_arch or DEFAULT_DET_ARCH
    reco = reco_arch or DEFAULT_RECO_ARCH
    key = (det, reco, bool(assume_straight_pages))
    with _PREDICTOR_LOAD_LOCK:
        predictor = _PREDICTOR_CACHE.get(key)
        if predictor is None:
            os.environ.setdefault("OMP_THREAD_LIMIT", "1")
            import torch
            from doctr.models import ocr_predictor

            predictor = ocr_predictor(
                det_arch=det,
                reco_arch=reco,
                pretrained=True,
                assume_straight_pages=assume_straight_pages,
            )
            if torch.cuda.is_available():
                predictor = predictor.cuda()
            try:  # hạ ngưỡng nhị phân hóa để phát hiện cả chữ mờ, chữ nhỏ, chữ trên nền màu
                post = predictor.det_predictor.model.postprocessor
                post.bin_thresh = float(os.environ.get("DOCTR_BIN_THRESH", "0.2"))
                post.box_thresh = float(os.environ.get("DOCTR_BOX_THRESH", "0.1"))
            except Exception:
                pass
            _PREDICTOR_CACHE[key] = predictor
        return predictor


def load_image(image_input):
    """Đọc ảnh từ đường dẫn, bytes, PIL.Image hoặc numpy.ndarray thành mảng RGB uint8."""
    if isinstance(image_input, np.ndarray):
        if image_input.size == 0:
            raise ValueError("Ảnh đầu vào rỗng.")
        return _to_rgb(image_input.copy())

    if isinstance(image_input, Image.Image):
        img = ImageOps.exif_transpose(image_input)
        return np.array(img.convert("RGB"))

    if isinstance(image_input, (bytes, bytearray)):
        if not image_input:
            raise ValueError("Dữ liệu bytes ảnh rỗng.")
        with Image.open(io.BytesIO(image_input)) as img:
            img = ImageOps.exif_transpose(img)
            return np.array(img.convert("RGB"))

    if isinstance(image_input, (str, Path)):
        path = Path(image_input)
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy file ảnh: {path}")
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img)
            return np.array(img.convert("RGB"))

    raise TypeError(
        "image_input phải là đường dẫn (str/Path), bytes, PIL.Image hoặc numpy.ndarray."
    )


def _to_rgb(image):
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.ndim == 3:
        channels = image.shape[2]
        if channels == 4:
            return cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
        if channels == 3:
            return image
        if channels == 1:
            return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2RGB)
    raise ValueError(f"Số chiều/kênh ảnh không hợp lệ: {image.shape}")


def _to_grayscale(image):
    if image.ndim == 2:
        return image
    if image.ndim == 3:
        channels = image.shape[2]
        if channels == 4:
            return cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
        if channels == 3:
            return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        return image[:, :, 0]
    raise ValueError(f"Số chiều ảnh không hợp lệ: {image.ndim}")


def preprocess_image(
    image,
    min_width=800,
    max_width=1600,
    invert=False,
    enhance=False,
    binarize=False,
):
    """Tiền xử lý ảnh RGB cho docTR: chuẩn hóa kích thước, tăng tương phản nhẹ (CLAHE trên kênh L)."""
    rgb = _to_rgb(image)
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    height, width = rgb.shape[:2]
    if width == 0 or height == 0:
        raise ValueError("Kích thước ảnh đầu vào bằng 0.")

    if min_width and width < min_width:
        scale = min(min_width / float(width), 3.0)
        new_size = (int(round(width * scale)), int(round(height * scale)))
        rgb = cv2.resize(rgb, new_size, interpolation=cv2.INTER_CUBIC)
    elif max_width and width > max_width:
        scale = max_width / float(width)
        new_size = (int(round(width * scale)), int(round(height * scale)))
        rgb = cv2.resize(rgb, new_size, interpolation=cv2.INTER_AREA)

    if invert:
        rgb = cv2.bitwise_not(rgb)

    if enhance:
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        l_ch = clahe.apply(l_ch)
        rgb = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2RGB)

    if binarize:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        rgb = cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)

    return np.ascontiguousarray(rgb)


def clean_ocr_text(text):
    """Chuẩn hóa text đầu ra của OCR: NFC, bỏ ký tự rác và dòng thuần ký hiệu, giữ ngắt dòng."""
    if not text:
        return ""

    text = unicodedata.normalize("NFC", str(text))
    text = text.replace("\x0c", "").replace("\u200b", "").replace("\ufeff", "")

    lines = []
    for raw_line in text.splitlines():
        line = re.sub(r"[ \t]+", " ", raw_line).strip()
        if line and any(ch.isalnum() for ch in line):
            lines.append(line)
    return "\n".join(lines)


def _geom_box(geom):
    """(x_giữa, y_giữa, cao) tương đối 0..1 từ hình học 2 điểm hoặc 4 điểm của docTR."""
    xs = [pt[0] for pt in geom]
    ys = [pt[1] for pt in geom]
    return (min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0, max(ys) - min(ys)


def _run_doctr(predictor, rgb_image, min_conf=25):
    with _PREDICTOR_RUN_LOCK:
        doc_result = predictor([rgb_image])
    exported = doc_result.export()

    lines = []
    items = []
    confs = []
    for page in exported.get("pages", []):
        for block in page.get("blocks", []):
            for line in block.get("lines", []):
                words = []
                line_confs = []
                for w in line.get("words", []):
                    val = str(w.get("value", "")).strip()
                    conf = float(w.get("confidence", 0.0)) * 100.0
                    if not val or conf < min_conf:
                        continue
                    if not any(ch.isalnum() for ch in val) and conf < 75:
                        continue
                    words.append(val)
                    confs.append(conf)
                    line_confs.append(conf)
                if words:
                    joined = " ".join(words)
                    lines.append(joined)
                    text_line = clean_ocr_text(joined)
                    geom = line.get("geometry")
                    if text_line and geom:
                        x, y, h = _geom_box(geom)
                        items.append({
                            "text": text_line, "x": x, "y": y, "h": h,
                            "conf": sum(line_confs) / len(line_confs),
                        })

    text = clean_ocr_text("\n".join(lines))
    avg_conf = round(sum(confs) / len(confs), 2) if confs else 0.0
    return {"text": text, "confidence": avg_conf, "lines": items}


def _score_candidate(result):
    text = result.get("text", "")
    conf = result.get("confidence", 0.0)
    alnum_count = sum(1 for ch in text if ch.isalnum())
    if alnum_count == 0:
        return 0.0
    length_factor = min(alnum_count, 40) / 40.0
    return round(conf * (0.65 + 0.35 * length_factor), 2)


def _is_dark_cover(image):
    return float(np.median(_to_grayscale(image))) < 110.0


def _recognize_with_strategy(
    predictor,
    raw_image,
    preprocess=True,
    min_conf=25,
    smart_retry=True,
    enhance=False,
):
    primary_img = preprocess_image(raw_image, enhance=enhance) if preprocess else _to_rgb(raw_image)
    best_result = _run_doctr(predictor, primary_img, min_conf=min_conf)
    best_score = _score_candidate(best_result)

    if not smart_retry:
        return best_result

    alnum_count = sum(1 for ch in best_result["text"] if ch.isalnum())
    if best_result["confidence"] >= 70.0 and alnum_count >= 6:
        return best_result

    candidates = []
    if preprocess and not enhance:
        candidates.append(preprocess_image(raw_image, enhance=True))
    if preprocess and _is_dark_cover(raw_image):
        candidates.append(preprocess_image(raw_image, invert=True, enhance=True))

    for cand_img in candidates:
        res = _run_doctr(predictor, cand_img, min_conf=min_conf)
        score = _score_candidate(res)
        if score > best_score:
            best_result = res
            best_score = score

    return best_result


def _make_cache_key(image, det_arch, reco_arch, preprocess, min_conf, smart_retry, enhance):
    contiguous = np.ascontiguousarray(image)
    digest = hashlib.sha256(memoryview(contiguous)).hexdigest()
    return (
        digest,
        contiguous.shape,
        contiguous.dtype.str,
        det_arch,
        reco_arch,
        preprocess,
        min_conf,
        smart_retry,
        enhance,
    )


def extract_text_with_confidence(
    image_input,
    det_arch=None,
    reco_arch=None,
    preprocess=True,
    min_conf=25,
    smart_retry=True,
    use_cache=True,
    enhance=False,
    **_ignored,
):
    """Nhận dạng ảnh bìa sách bằng docTR, trả về `{"text": ..., "confidence": ...}`."""
    image = load_image(image_input)
    det = det_arch or DEFAULT_DET_ARCH
    reco = reco_arch or DEFAULT_RECO_ARCH
    cache_key = None
    if use_cache:
        cache_key = _make_cache_key(
            image, det, reco, preprocess, min_conf, smart_retry, enhance
        )
        with _OCR_CACHE_LOCK:
            cached = _OCR_CACHE.get(cache_key)
            if cached is not None:
                _OCR_CACHE.move_to_end(cache_key)
                return dict(cached)

    predictor = get_ocr_predictor(det_arch=det, reco_arch=reco)
    result = _recognize_with_strategy(
        predictor,
        image,
        preprocess=preprocess,
        min_conf=min_conf,
        smart_retry=smart_retry,
        enhance=enhance,
    )

    if use_cache and cache_key is not None:
        with _OCR_CACHE_LOCK:
            _OCR_CACHE[cache_key] = dict(result)
            _OCR_CACHE.move_to_end(cache_key)
            while len(_OCR_CACHE) > _OCR_CACHE_MAXSIZE:
                _OCR_CACHE.popitem(last=False)

    return result


def _make_bands(h, w, overlap=0.25):
    """Chia ảnh thành 2-3 dải chồng nhau theo cạnh dài (bìa sách dọc -> các dải ngang)."""
    length = max(h, w)
    ratio = length / float(max(min(h, w), 1))
    n = 2 if ratio < 1.35 else 3
    size = length / (n - (n - 1) * overlap)
    step = size * (1.0 - overlap)
    return [(int(round(i * step)), int(round(min(length, i * step + size)))) for i in range(n)]


def _contrast_variant(rgb):
    """Chọn kênh màu có độ tương phản cao nhất (chữ trắng trên nền đỏ rõ nhất ở kênh G/B) + CLAHE."""
    chans = [rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2], cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)]
    best = max(chans, key=lambda c: float(c.std()))
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    return cv2.cvtColor(clahe.apply(best), cv2.COLOR_GRAY2RGB)


def merge_ocr_lines(groups, same_area=0.10):
    """Gộp dòng chữ từ nhiều lượt OCR: bỏ dòng trùng (so không dấu), giữ bản chắc hơn / dài hơn,
    sắp xếp từ trên xuống dưới."""
    merged = []
    for group in groups:
        for it in group:
            key = strip_accents(it["text"])
            if len(key) < 2:
                continue
            same = None
            for m in merged:
                if abs(m["y"] - it["y"]) > same_area or abs(m["x"] - it["x"]) > 0.6:
                    continue
                mk = m["key"]
                short = min(key, mk, key=len)
                if key == mk or SequenceMatcher(None, key, mk).ratio() >= 0.86:
                    same = (m, it["conf"] > m["conf"])
                elif len(short) >= 4 and (key in mk or mk in key):
                    same = (m, len(key) > len(mk))
                if same:
                    break
            if same:
                m, replace = same
                if replace:
                    m.update(text=it["text"], key=key, conf=it["conf"], h=max(m["h"], it["h"]))
            else:
                merged.append({**it, "key": key})
    merged.sort(key=lambda m: (round(m["y"] * 50), m["x"]))
    text = "\n".join(m["text"] for m in merged)
    conf = round(sum(m["conf"] for m in merged) / len(merged), 2) if merged else 0.0
    lines = [{k: v for k, v in m.items() if k != "key"} for m in merged]
    return {"text": text, "confidence": conf, "lines": lines}


def extract_text_deep(
    image_input,
    base=None,
    det_arch=None,
    reco_arch=None,
    min_conf=20,
    use_cache=True,
    **_ignored,
):
    """Đọc kỹ TOÀN BỘ ảnh: lượt đọc cả ảnh (base, nếu đã có) + các dải chồng nhau phóng to
    với kênh tương phản cao nhất, rồi gộp. Bắt được chữ nhỏ / chữ trên nền màu mà 1 lượt bỏ sót."""
    image = load_image(image_input)
    det = det_arch or DEFAULT_DET_ARCH
    reco = reco_arch or DEFAULT_RECO_ARCH
    cache_key = None
    if use_cache:
        cache_key = _make_cache_key(image, det, reco, True, min_conf, False, "deep")
        with _OCR_CACHE_LOCK:
            cached = _OCR_CACHE.get(cache_key)
            if cached is not None:
                _OCR_CACHE.move_to_end(cache_key)
                return dict(cached)

    predictor = get_ocr_predictor(det_arch=det, reco_arch=reco)
    height, width = image.shape[:2]
    groups = []
    if base and base.get("lines"):
        groups.append(base["lines"])
    else:
        whole = _recognize_with_strategy(predictor, image, smart_retry=False, min_conf=25)
        groups.append(whole.get("lines", []))

    horizontal = height >= width           # bìa dọc -> chia dải ngang
    total = float(height if horizontal else width)
    for a, b in _make_bands(height, width):
        crop = image[a:b, :] if horizontal else image[:, a:b]
        prepared = _contrast_variant(preprocess_image(crop))
        res = _run_doctr(predictor, prepared, min_conf=min_conf)
        off, span = a / total, (b - a) / total
        tile = []
        for ln in res["lines"]:
            if horizontal:
                tile.append({**ln, "y": off + ln["y"] * span, "h": ln["h"] * span})
            else:
                tile.append({**ln, "x": off + ln["x"] * span})
        groups.append(tile)

    result = merge_ocr_lines(groups)
    if use_cache and cache_key is not None:
        with _OCR_CACHE_LOCK:
            _OCR_CACHE[cache_key] = dict(result)
            _OCR_CACHE.move_to_end(cache_key)
            while len(_OCR_CACHE) > _OCR_CACHE_MAXSIZE:
                _OCR_CACHE.popitem(last=False)
    return result


def extract_text(
    image_input,
    det_arch=None,
    reco_arch=None,
    preprocess=True,
    min_conf=25,
    smart_retry=True,
    use_cache=True,
    enhance=False,
    **extra_kwargs,
):
    """Nhận dạng và trả về chuỗi text OCR nhiều dòng từ một ảnh bìa sách."""
    return extract_text_with_confidence(
        image_input=image_input,
        det_arch=det_arch,
        reco_arch=reco_arch,
        preprocess=preprocess,
        min_conf=min_conf,
        smart_retry=smart_retry,
        use_cache=use_cache,
        enhance=enhance,
        **extra_kwargs,
    )["text"]


def extract_text_batch(image_inputs, max_workers=None, **ocr_kwargs):
    """Chạy OCR song song cho nhiều ảnh bìa sách."""
    items = list(image_inputs)
    if not items:
        return []
    workers = max_workers or min(len(items), os.cpu_count() or 4)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(extract_text, item, **ocr_kwargs) for item in items]
        return [f.result() for f in futures]


# ==============================================================================
# 3. KEYWORD EXTRACTOR (UNDERTHESEA - THEO CÁCH CỦA DUY)
# ==============================================================================


def normalize(s):
    """Chuẩn hóa chữ thường, NFC, '&' -> 'và', bỏ dấu câu, gộp khoảng trắng."""
    s = unicodedata.normalize("NFC", str(s)).lower()
    s = s.replace("&", " và ").replace("_", " ")
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def noun_phrases_by_frequency(tagged):
    """Gom các từ danh từ liền nhau thành cụm, xếp theo số lần xuất hiện."""
    phrases, current = [], []
    for word, tag in tagged:
        if tag in NOUN_TAGS:
            current.append(word)
        elif current:
            phrases.append(" ".join(current))
            current = []
    if current:
        phrases.append(" ".join(current))
    return [p for p, _count in Counter(p.lower() for p in phrases).most_common()]


def extract_keywords(text, k=5):
    """Trả về tối đa k từ khóa (danh sách chuỗi) từ text OCR của một bìa sách."""
    from underthesea import pos_tag

    text = text.replace("[?]", " ")
    tagged = []
    for line in text.splitlines():
        if line.strip():
            tagged.extend(pos_tag(line))
            tagged.append(("", "O"))

    result = []
    for phrase in noun_phrases_by_frequency(tagged):
        p = normalize(phrase)
        if p and p not in result:
            result.append(p)
    return result[:k]


# ==============================================================================
# 4. LOGIC SEARCH SÁCH TRÊN DỮ LIỆU MẪU
# ==============================================================================


def load_books(data_path=None):
    """Đọc danh sách sách từ file JSON (nếu có) hoặc dùng SAMPLE_BOOKS nhúng sẵn."""
    if data_path:
        with Path(data_path).open("r", encoding="utf-8") as f:
            return json.load(f)
    return list(SAMPLE_BOOKS)


def strip_accents(text):
    """Bỏ dấu tiếng Việt để đối chiếu khi OCR bị mất hoặc sai dấu."""
    s = normalize(text).replace("đ", "d")
    decomposed = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def _similarity(a, b):
    if not a or not b:
        return 0.0
    if a == b:
        return 100.0
    if _rapidfuzz is not None:
        return float(_rapidfuzz.WRatio(a, b))
    return round(SequenceMatcher(None, a, b).ratio() * 100.0, 2)


def _match_phrase_against_field(phrase_norm, phrase_ascii, field_norm, field_ascii):
    if not phrase_norm or not field_norm:
        return 0.0
    if phrase_norm == field_norm:
        return 100.0
    if len(phrase_norm) >= 3 and (
        f" {phrase_norm} " in f" {field_norm} "
        or f" {field_norm} " in f" {phrase_norm} "
    ):
        return 96.0

    if phrase_ascii == field_ascii:
        return 94.0
    if len(phrase_ascii) >= 3 and (
        f" {phrase_ascii} " in f" {field_ascii} "
        or f" {field_ascii} " in f" {phrase_ascii} "
    ):
        return 90.0

    sim_accented = _similarity(phrase_norm, field_norm)
    sim_ascii = _similarity(phrase_ascii, field_ascii)
    return round(max(sim_accented, sim_ascii * 0.95), 2)


def _book_fields(book):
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


def prepare_index(books):
    """Tính sẵn trường đã chuẩn hóa của từng sách (làm 1 lần lúc khởi động, không làm lại mỗi lần quét)."""
    index = []
    for book in books:
        title_norm = normalize(book.get("title", ""))
        index.append((book, _book_fields(book), (title_norm, strip_accents(title_norm))))
    return index


def _score_book(book, keyword_pairs, raw_text_norm, raw_text_ascii, fields=None, title_pair=None):
    if fields is None:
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

    if kw_scores:
        kw_scores_sorted = sorted(kw_scores, reverse=True)
        top_avg = sum(kw_scores_sorted[:3]) / min(len(kw_scores_sorted), 3)
        coverage_bonus = min(len(matched_keywords), 4) * 3.5
        keyword_total = min(100.0, top_avg + coverage_bonus)
    else:
        keyword_total = 0.0

    if title_pair is None:
        _t = normalize(book.get("title", ""))
        title_pair = (_t, strip_accents(_t))
    title_norm, title_ascii = title_pair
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


def search_books(keywords, raw_text="", books=None, top_k=5, min_score=40.0, index=None):
    """Truy vấn danh sách sách phù hợp nhất từ từ khóa OCR.

    Truyền `index=prepare_index(books)` để dùng chỉ mục tính sẵn (nhanh hơn rõ rệt khi CSDL lớn).
    """
    if index is None:
        index = prepare_index(books if books is not None else SAMPLE_BOOKS)

    keyword_pairs, seen_kw = [], set()
    for kw in keywords or []:
        kw_norm = normalize(kw)
        if kw_norm and kw_norm not in seen_kw:
            seen_kw.add(kw_norm)
            keyword_pairs.append((kw, kw_norm, strip_accents(kw_norm)))

    raw_text_norm = normalize(raw_text) if raw_text else ""
    raw_text_ascii = strip_accents(raw_text_norm) if raw_text_norm else ""

    if not keyword_pairs and not raw_text_norm:
        return []

    scored = []
    for book, fields, title_pair in index:
        score, matched = _score_book(
            book, keyword_pairs, raw_text_norm, raw_text_ascii, fields=fields, title_pair=title_pair
        )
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


def search_by_query(query, books=None, top_k=5, min_score=40.0, index=None):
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
        index=index,
    )


# ==============================================================================
# 5. PIPELINE NỐI TRỌN LUỒNG & BACKEND HTTP SERVER
# ==============================================================================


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

    book_list = books if books is not None else SAMPLE_BOOKS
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


def _parse_int_param(raw_val, default, min_val=1, max_val=50):
    try:
        val = int(raw_val)
    except (TypeError, ValueError):
        return default
    return max(min_val, min(max_val, val))


def _extract_multipart_file_and_fields(content_type, body):
    header = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
    msg = BytesParser(policy=email_policy).parsebytes(header + body)
    if not msg.is_multipart():
        raise ValueError("Payload multipart không hợp lệ.")

    image_bytes = None
    fields = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if filename is not None or name in ("file", "image"):
            if payload:
                image_bytes = payload
        elif name:
            fields[name] = payload.decode("utf-8", errors="replace").strip()

    if not image_bytes:
        raise ValueError("Thiếu file ảnh trong form-data (field `file` hoặc `image`).")
    return image_bytes, fields


def _decode_base64_image(raw_b64):
    if not raw_b64 or not isinstance(raw_b64, str):
        raise ValueError("Thiếu chuỗi `image_base64`.")
    if "," in raw_b64 and raw_b64.strip().startswith("data:"):
        raw_b64 = raw_b64.split(",", 1)[1]
    try:
        return base64.b64decode(raw_b64, validate=True)
    except Exception as exc:
        raise ValueError("Chuỗi `image_base64` không hợp lệ.") from exc


class BookSearchHandler(BaseHTTPRequestHandler):
    """HTTP Handler cho các endpoint /health, /books, /search, /scan."""

    books_cache = SAMPLE_BOOKS
    scan_fn = staticmethod(process_book_cover)

    def _get_books(self):
        return self.__class__.books_cache

    def _send_json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            self._send_json(HTTPStatus.OK, {"status": "ok"})
            return

        if parsed.path == "/books":
            books = self._get_books()
            self._send_json(HTTPStatus.OK, {"total": len(books), "books": books})
            return

        if parsed.path == "/search":
            params = parse_qs(parsed.query)
            query = params.get("q", [""])[0].strip()
            if not query:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "Thiếu tham số truy vấn `q`."},
                )
                return
            top_k = _parse_int_param(params.get("top_k", ["5"])[0], default=5)
            results = search_by_query(query, books=self._get_books(), top_k=top_k)
            self._send_json(HTTPStatus.OK, {"query": query, "results": results})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Không tìm thấy endpoint."})

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path != "/scan":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Không tìm thấy endpoint."})
            return

        content_length = int(self.headers.get("Content-Length", "0") or 0)
        if content_length <= 0:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Request body rỗng."})
            return

        body = self.rfile.read(content_length)
        content_type = self.headers.get("Content-Type", "")
        params = parse_qs(parsed.query)
        top_k = _parse_int_param(params.get("top_k", ["5"])[0], default=5)
        k_keywords = _parse_int_param(params.get("k_keywords", ["5"])[0], default=5)

        try:
            if "multipart/form-data" in content_type:
                image_bytes, fields = _extract_multipart_file_and_fields(content_type, body)
                top_k = _parse_int_param(fields.get("top_k"), default=top_k)
                k_keywords = _parse_int_param(fields.get("k_keywords"), default=k_keywords)
            elif "application/json" in content_type:
                payload = json.loads(body.decode("utf-8"))
                image_bytes = _decode_base64_image(payload.get("image_base64"))
                top_k = _parse_int_param(payload.get("top_k"), default=top_k)
                k_keywords = _parse_int_param(payload.get("k_keywords"), default=k_keywords)
            else:
                image_bytes = body

            result = self.scan_fn(
                image_bytes,
                top_k=top_k,
                k_keywords=k_keywords,
                books=self._get_books(),
            )
            self._send_json(HTTPStatus.OK, result)
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": f"Lỗi xử lý ảnh: {exc}"},
            )

    def log_message(self, format, *args):
        print(f"[server] {self.address_string()} - {format % args}")


def create_server(host="127.0.0.1", port=8000, handler_cls=BookSearchHandler):
    return ThreadingHTTPServer((host, port), handler_cls)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Book Cover OCR & Search All-in-One")
    parser.add_argument("image", nargs="?", help="Đường dẫn ảnh bìa sách để OCR & tìm kiếm")
    parser.add_argument("--serve", action="store_true", help="Chạy HTTP Backend server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.serve:
        httpd = create_server(host=args.host, port=args.port)
        print(f"Server đang chạy tại http://{args.host}:{args.port}")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nĐã dừng server.")
            httpd.server_close()
    elif args.image:
        print(json.dumps(process_book_cover(args.image), ensure_ascii=False, indent=2))
    else:
        parser.print_help()
