# -*- coding: utf-8 -*-
"""
server.py

Backend HTTP API nhẹ cho App tìm kiếm sách từ ảnh bìa (không cần cài thêm web framework).

Endpoints:
    GET  /health               Kiểm tra trạng thái server
    GET  /books                Lấy toàn bộ danh sách sách mẫu
    GET  /search?q=...&top_k=5 Tìm sách theo chuỗi truy vấn
    POST /scan                 Nhận ảnh bìa (multipart/form-data field `file`, JSON `image_base64`,
                               hoặc raw image bytes) và trả về {ocr_text, keywords, results, timing_ms}

Chạy server:
    python server.py --host 127.0.0.1 --port 8000
"""

import argparse
import base64
import json
from email.parser import BytesParser
from email.policy import default as email_policy
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from pipeline import process_book_cover
from search_module import load_books, search_by_query


def _parse_int_param(raw_val, default, min_val=1, max_val=50):
    """Ép kiểu tham số số nguyên an toàn trong khoảng [min_val, max_val]."""
    try:
        val = int(raw_val)
    except (TypeError, ValueError):
        return default
    return max(min_val, min(max_val, val))


def _extract_multipart_file_and_fields(content_type, body):
    """Tách file ảnh và các trường form từ request multipart/form-data bằng stdlib email."""
    header = (
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
    )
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
    """Giải mã chuỗi base64 (hỗ trợ cả dạng data URI `data:image/...;base64,...`)."""
    if not raw_b64 or not isinstance(raw_b64, str):
        raise ValueError("Thiếu chuỗi `image_base64`.")
    if "," in raw_b64 and raw_b64.strip().startswith("data:"):
        raw_b64 = raw_b64.split(",", 1)[1]
    try:
        return base64.b64decode(raw_b64, validate=True)
    except Exception as exc:
        raise ValueError("Chuỗi `image_base64` không hợp lệ.") from exc


class BookSearchHandler(BaseHTTPRequestHandler):
    """HTTP Request Handler xử lý các API tìm kiếm sách."""

    # Có thể ghi đè khi test để inject mock hoặc dữ liệu tùy chỉnh
    books_cache = None
    scan_fn = staticmethod(process_book_cover)

    def _get_books(self):
        if self.__class__.books_cache is None:
            self.__class__.books_cache = load_books()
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
            self._send_json(
                HTTPStatus.OK,
                {"query": query, "results": results},
            )
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Không tìm thấy endpoint."})

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path != "/scan":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Không tìm thấy endpoint."})
            return

        content_length = int(self.headers.get("Content-Length", "0") or 0)
        if content_length <= 0:
            self._send_json(
                HTTPStatus.BAD_REQUEST, {"error": "Request body rỗng."}
            )
            return

        body = self.rfile.read(content_length)
        content_type = self.headers.get("Content-Type", "")
        params = parse_qs(parsed.query)
        top_k = _parse_int_param(params.get("top_k", ["5"])[0], default=5)
        k_keywords = _parse_int_param(params.get("k_keywords", ["5"])[0], default=5)

        try:
            if "multipart/form-data" in content_type:
                image_bytes, fields = _extract_multipart_file_and_fields(
                    content_type, body
                )
                top_k = _parse_int_param(fields.get("top_k"), default=top_k)
                k_keywords = _parse_int_param(
                    fields.get("k_keywords"), default=k_keywords
                )
            elif "application/json" in content_type:
                payload = json.loads(body.decode("utf-8"))
                image_bytes = _decode_base64_image(payload.get("image_base64"))
                top_k = _parse_int_param(payload.get("top_k"), default=top_k)
                k_keywords = _parse_int_param(
                    payload.get("k_keywords"), default=k_keywords
                )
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
        """Giữ log gọn trên stdout."""
        print(f"[server] {self.address_string()} - {format % args}")


def create_server(host="127.0.0.1", port=8000, handler_cls=BookSearchHandler):
    """Khởi tạo ThreadingHTTPServer để chạy trực tiếp hoặc dùng trong test."""
    return ThreadingHTTPServer((host, port), handler_cls)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backend OCR & Tìm kiếm sách")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    httpd = create_server(host=args.host, port=args.port)
    print(f"Server đang chạy tại http://{args.host}:{args.port}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nĐã dừng server.")
        httpd.server_close()
