# -*- coding: utf-8 -*-
"""
ocr_module.py

Module nhận dạng chữ (OCR) tối ưu từ ảnh bìa sách, để ghép vào App.
Tool: Tesseract OCR (pytesseract), đạt điểm cao nhất trong 5 tool OCR đã test.

Các tối ưu tích hợp sẵn:
- Tự giới hạn kích thước ảnh trong dải tối ưu cho Tesseract (`min_width=1000`, `max_width=1600`):
  tránh ảnh điện thoại quá lớn làm chậm LSTM và giảm độ chính xác.
- Tiền xử lý giữ sắc cạnh chữ in trên bìa: grayscale -> bilateralFilter -> CLAHE -> làm nét nhẹ
  (unsharp mask) -> thêm viền padding.
- Thiết lập `--dpi 300` và `OMP_THREAD_LIMIT=1` giảm overhead đa luồng OpenMP của Tesseract trên Windows.
- Cơ chế **Smart Retry** theo điểm tin cậy (`image_to_data`): mặc định chỉ chạy 1 pass nhanh; nếu
  ảnh bìa nền tối (chữ trắng), bố cục rời rạc (`--psm 11`) hoặc tương phản phức tạp cho độ tin cậy
  thấp, tự động thử phương án dự phòng và chọn kết quả tốt nhất.
- Lọc nhiễu đồ họa/hoa văn có confidence quá thấp (`min_conf`) và hỗ trợ chạy song song `extract_text_batch`.

Cài đặt:
    pip install pytesseract pillow opencv-python numpy
    Cài thêm Tesseract OCR engine và gói ngôn ngữ tiếng Việt (vie) + tiếng Anh (eng).

Cách dùng:
    from ocr_module import extract_text
    text = extract_text("bia_sach.jpg")
"""

import hashlib
import io
import os
import re
import shutil
import threading
import unicodedata
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

DEFAULT_LANG = "vie+eng"
DEFAULT_CONFIG = "--oem 3 --psm 3 --dpi 300"
SPARSE_CONFIG = "--oem 3 --psm 11 --dpi 300"

_WINDOWS_TESSERACT_CANDIDATES = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    str(Path.home() / "AppData" / "Local" / "Programs" / "Tesseract-OCR" / "tesseract.exe"),
)


def _get_pytesseract(tesseract_cmd=None):
    """Import pytesseract và cấu hình đường dẫn binary + OpenMP tối ưu cho 1 ảnh/tiến trình."""
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    import pytesseract

    if tesseract_cmd:
        cmd_path = Path(tesseract_cmd)
        if not cmd_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy tesseract tại: {tesseract_cmd}")
        pytesseract.pytesseract.tesseract_cmd = str(cmd_path)
        return pytesseract

    if shutil.which("tesseract"):
        return pytesseract

    if os.name == "nt":
        for candidate in _WINDOWS_TESSERACT_CANDIDATES:
            if Path(candidate).is_file():
                pytesseract.pytesseract.tesseract_cmd = candidate
                return pytesseract

    return pytesseract


def load_image(image_input):
    """Đọc ảnh từ đường dẫn, bytes, PIL.Image hoặc numpy.ndarray thành mảng RGB/Grayscale.

    Dùng PIL để đọc đường dẫn có dấu tiếng Việt ổn định trên Windows và tự xoay ảnh theo EXIF.
    """
    if isinstance(image_input, np.ndarray):
        if image_input.size == 0:
            raise ValueError("Ảnh đầu vào rỗng.")
        return image_input.copy()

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


def _to_grayscale(image):
    """Chuyển ảnh về mảng 2D grayscale, giữ nguyên nếu đã là ảnh xám."""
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
    min_width=1000,
    max_width=1600,
    invert=False,
    binarize=False,
):
    """Tiền xử lý tối ưu cho ảnh bìa sách.

    - Đưa chiều rộng vào dải tối ưu [min_width, max_width] để vừa rõ nét vừa nhanh.
    - Lọc nhiễu giữ cạnh (`bilateralFilter`) + tăng tương phản cục bộ (`CLAHE`) + làm nét nhẹ.
    - Tùy chọn đảo màu (`invert=True` cho chữ trắng trên nền tối) hoặc nhị phân hóa Otsu.
    """
    gray = _to_grayscale(image)
    height, width = gray.shape[:2]
    if width == 0 or height == 0:
        raise ValueError("Kích thước ảnh đầu vào bằng 0.")

    if min_width and width < min_width:
        scale = min(min_width / float(width), 3.0)
        new_size = (int(round(width * scale)), int(round(height * scale)))
        gray = cv2.resize(gray, new_size, interpolation=cv2.INTER_CUBIC)
    elif max_width and width > max_width:
        scale = max_width / float(width)
        new_size = (int(round(width * scale)), int(round(height * scale)))
        gray = cv2.resize(gray, new_size, interpolation=cv2.INTER_AREA)

    if invert:
        gray = cv2.bitwise_not(gray)

    # Giảm nhiễu nhẹ giữ sắc cạnh chữ, tăng tương phản cục bộ rồi làm nét bằng unsharp mask
    gray = cv2.bilateralFilter(gray, d=5, sigmaColor=45, sigmaSpace=45)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.0)
    gray = cv2.addWeighted(gray, 1.3, blurred, -0.3, 0)

    if binarize:
        _, gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Thêm viền tránh chữ sát mép bìa bị cắt mất nét
    return cv2.copyMakeBorder(gray, 12, 12, 12, 12, cv2.BORDER_REPLICATE)


def clean_ocr_text(text):
    """Chuẩn hóa text đầu ra của Tesseract: NFC, bỏ \\x0c, dòng rác thuần ký hiệu, giữ ngắt dòng."""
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


def _run_tesseract_data(pytesseract, image, lang, config, min_conf=25):
    """Chạy `image_to_data` 1 pass duy nhất để lấy cả text sạch lẫn confidence trung bình."""
    data = pytesseract.image_to_data(
        image, lang=lang, config=config, output_type=pytesseract.Output.DICT
    )

    lines = {}
    confs = []
    total = len(data.get("text", []))
    block_nums = data.get("block_num", [0] * total)
    par_nums = data.get("par_num", [0] * total)
    line_nums = data.get("line_num", [0] * total)
    raw_texts = data.get("text", [])
    raw_confs = data.get("conf", [])

    for i in range(total):
        word = str(raw_texts[i]).strip()
        try:
            conf = float(raw_confs[i])
        except (TypeError, ValueError):
            conf = -1.0

        if not word or conf < min_conf:
            continue

        # Bỏ token chỉ gồm 1-2 ký tự rác không phải chữ/số (thường do hoa văn bìa sách)
        if not any(ch.isalnum() for ch in word) and conf < 75:
            continue

        line_key = (block_nums[i], par_nums[i], line_nums[i])
        lines.setdefault(line_key, []).append(word)
        confs.append(conf)

    text = clean_ocr_text("\n".join(" ".join(words) for words in lines.values()))
    avg_conf = round(sum(confs) / len(confs), 2) if confs else 0.0
    return {"text": text, "confidence": avg_conf}


def _score_candidate(result):
    """Đánh giá chất lượng ứng viên OCR dựa trên độ tin cậy và lượng ký tự chữ/số hợp lệ."""
    text = result.get("text", "")
    conf = result.get("confidence", 0.0)
    alnum_count = sum(1 for ch in text if ch.isalnum())
    if alnum_count == 0:
        return 0.0
    # Thưởng nhẹ theo số ký tự hợp lệ (bão hòa quanh 40 ký tự) để tránh chuỗi 1 từ ngẫu nhiên thắng
    length_factor = min(alnum_count, 40) / 40.0
    return round(conf * (0.65 + 0.35 * length_factor), 2)


def _is_dark_cover(image):
    """Kiểm tra nhanh ảnh bìa có nền tối (chữ sáng) hay không."""
    gray = _to_grayscale(image)
    return float(np.median(gray)) < 110.0


def _recognize_with_strategy(
    pytesseract,
    raw_image,
    lang=DEFAULT_LANG,
    config=DEFAULT_CONFIG,
    preprocess=True,
    min_conf=25,
    smart_retry=True,
):
    """Chạy OCR với cấu hình chính và tự thử phương án dự phòng nếu kết quả ban đầu yếu."""
    primary_img = preprocess_image(raw_image) if preprocess else raw_image
    best_result = _run_tesseract_data(
        pytesseract, primary_img, lang=lang, config=config, min_conf=min_conf
    )
    best_score = _score_candidate(best_result)

    if not smart_retry:
        return best_result

    alnum_count = sum(1 for ch in best_result["text"] if ch.isalnum())
    needs_retry = best_result["confidence"] < 70.0 or alnum_count < 6
    if not needs_retry:
        return best_result

    candidates = []
    if preprocess and _is_dark_cover(raw_image):
        candidates.append((preprocess_image(raw_image, invert=True), config))
    if config != SPARSE_CONFIG:
        candidates.append((primary_img, SPARSE_CONFIG))
    if preprocess:
        candidates.append((preprocess_image(raw_image, binarize=True), config))

    for cand_img, cand_cfg in candidates:
        res = _run_tesseract_data(
            pytesseract, cand_img, lang=lang, config=cand_cfg, min_conf=min_conf
        )
        score = _score_candidate(res)
        if score > best_score:
            best_result = res
            best_score = score

    return best_result


_OCR_CACHE = OrderedDict()
_OCR_CACHE_LOCK = threading.Lock()
_OCR_CACHE_MAXSIZE = 64


def clear_cache():
    """Xóa bộ nhớ đệm kết quả OCR."""
    with _OCR_CACHE_LOCK:
        _OCR_CACHE.clear()


def _make_cache_key(image, lang, config, preprocess, min_conf, smart_retry, tesseract_cmd):
    """Tạo khóa cache nhanh bằng SHA-256 trực tiếp trên buffer pixel (không tốn công nén PNG)."""
    contiguous = np.ascontiguousarray(image)
    digest = hashlib.sha256(memoryview(contiguous)).hexdigest()
    return (
        digest,
        contiguous.shape,
        contiguous.dtype.str,
        lang,
        config,
        preprocess,
        min_conf,
        smart_retry,
        str(tesseract_cmd) if tesseract_cmd else None,
    )


def extract_text_with_confidence(
    image_input,
    lang=DEFAULT_LANG,
    config=DEFAULT_CONFIG,
    preprocess=True,
    min_conf=25,
    smart_retry=True,
    use_cache=True,
    tesseract_cmd=None,
):
    """Nhận dạng ảnh bìa sách, trả về `{"text": ..., "confidence": ...}` tối ưu độ chính xác."""
    image = load_image(image_input)
    cache_key = None
    if use_cache:
        cache_key = _make_cache_key(
            image, lang, config, preprocess, min_conf, smart_retry, tesseract_cmd
        )
        with _OCR_CACHE_LOCK:
            cached = _OCR_CACHE.get(cache_key)
            if cached is not None:
                _OCR_CACHE.move_to_end(cache_key)
                return dict(cached)

    pytesseract = _get_pytesseract(tesseract_cmd=tesseract_cmd)
    result = _recognize_with_strategy(
        pytesseract,
        image,
        lang=lang,
        config=config,
        preprocess=preprocess,
        min_conf=min_conf,
        smart_retry=smart_retry,
    )

    if use_cache and cache_key is not None:
        with _OCR_CACHE_LOCK:
            _OCR_CACHE[cache_key] = dict(result)
            _OCR_CACHE.move_to_end(cache_key)
            while len(_OCR_CACHE) > _OCR_CACHE_MAXSIZE:
                _OCR_CACHE.popitem(last=False)

    return result


def extract_text(
    image_input,
    lang=DEFAULT_LANG,
    config=DEFAULT_CONFIG,
    preprocess=True,
    min_conf=25,
    smart_retry=True,
    use_cache=True,
    tesseract_cmd=None,
):
    """Nhận dạng và trả về chuỗi text OCR nhiều dòng từ một ảnh bìa sách."""
    result = extract_text_with_confidence(
        image_input=image_input,
        lang=lang,
        config=config,
        preprocess=preprocess,
        min_conf=min_conf,
        smart_retry=smart_retry,
        use_cache=use_cache,
        tesseract_cmd=tesseract_cmd,
    )
    return result["text"]


def extract_text_batch(image_inputs, max_workers=None, **ocr_kwargs):
    """Chạy OCR song song cho nhiều ảnh bìa sách (tối ưu tốc độ khi chấm bộ test/batch)."""
    items = list(image_inputs)
    if not items:
        return []
    workers = max_workers or min(len(items), os.cpu_count() or 4)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(extract_text, item, **ocr_kwargs) for item in items]
        return [f.result() for f in futures]


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        print(extract_text(sys.argv[1]))
    else:
        print("Cách chạy demo: python ocr_module.py <duong_dan_anh_bia_sach>")
