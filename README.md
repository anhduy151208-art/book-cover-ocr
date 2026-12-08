# Book Cover OCR & Search Backend

Module chuẩn hóa **Tesseract OCR** và luồng **Backend & Search sách** (Tuần 1), ghép trực tiếp với `keyword_module.py`.

## Luồng xử lý

```text
Ảnh bìa sách ─▶ ocr_module.py ─▶ keyword_module.py ─▶ search_module.py ─▶ Kết quả sách
                  (Tesseract)       (underthesea)      (books_sample.json)
```

## Cấu trúc thư mục

| File | Chức năng |
| --- | --- |
| `ocr_module.py` | Module Tesseract OCR đã chuẩn hóa (tiền xử lý ảnh, Smart Retry cho bìa nền tối/chữ rời rạc, lọc nhiễu theo confidence, cache). |
| `keyword_module.py` | Module trích từ khóa bằng `underthesea` của Duy. |
| `search_module.py` | Logic tìm kiếm sách (hỗ trợ khớp có dấu, không dấu, khớp mờ `rapidfuzz` và tên sách nhiều dòng). |
| `books_sample.json` | Dữ liệu mẫu 12 đầu sách (`BK001`–`BK012`). |
| `pipeline.py` | Hàm `process_book_cover()` nối trọn luồng OCR -> Keyword -> Search. |
| `server.py` | Backend HTTP API (`/health`, `/books`, `/search`, `/scan`), bật sẵn CORS. |
| `requirements.txt` | Thư viện Python cần cài. |
| `test_ocr_module.py`, `test_pipeline_and_server.py` | Unit & integration tests. |

## Cài đặt nhanh trên máy mới

1. Cài **Tesseract OCR** (trên Windows dùng bộ cài UB-Mannheim và nhớ tick chọn gói ngôn ngữ **Vietnamese `vie`**).
2. Cài thư viện Python:
   ```bash
   pip install -r requirements.txt
   ```

## Cách sử dụng

### 1. Import trực tiếp trong Python
```python
from pipeline import process_book_cover

result = process_book_cover("bia_sach.jpg", top_k=5, k_keywords=5)
print(result["ocr_text"])
print(result["keywords"])
print(result["results"])
```

Hoặc chỉ dùng riêng bước OCR để nối vào `keyword_module.py`:
```python
from ocr_module import extract_text
from keyword_module import extract_keywords

text = extract_text("bia_sach.jpg")
keywords = extract_keywords(text, k=5)
```

### 2. Chạy Backend API cho Frontend / máy khác gọi vào
```bash
python server.py --host 0.0.0.0 --port 8000
```

- `GET /health` — Kiểm tra server.
- `GET /books` — Lấy danh sách sách mẫu.
- `GET /search?q=đắc nhân tâm&top_k=5` — Tìm sách theo từ khóa.
- `POST /scan` — Nhận ảnh bìa (`multipart/form-data` field `file`, hoặc JSON `{"image_base64": "..."}`), trả về:
  ```json
  {
    "ocr_text": "...",
    "ocr_confidence": 91.5,
    "keywords": ["..."],
    "results": [{"book": {...}, "score": 96.5, "matched_keywords": ["..."]}],
    "timing_ms": {"ocr": 0.0, "keywords": 0.0, "search": 0.0, "total": 0.0}
  }
  ```

### 3. Chạy kiểm thử tự động
```bash
python -m unittest discover -v
```
