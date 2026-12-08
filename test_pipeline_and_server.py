# -*- coding: utf-8 -*-
"""Integration tests cho search_module.py, pipeline.py và server.py."""

import base64
import io
import json
import unittest
import urllib.parse

from PIL import Image

import pipeline
import search_module
import server


def _make_png_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (120, 80), color=(240, 240, 240)).save(buf, format="PNG")
    return buf.getvalue()


class TestSearchModule(unittest.TestCase):
    def test_search_books_matches_multiline_vietnamese_book(self):
        keywords = ["dale carnegie", "đắc", "nhân", "tâm"]
        raw = "DALE CARNEGIE\nĐẮC\nNHÂN\nTÂM\nHow to Win Friends\n& Influence People"
        results = search_module.search_books(keywords, raw_text=raw, top_k=3)
        self.assertTrue(results)
        self.assertEqual(results[0]["book"]["id"], "BK001")
        self.assertGreaterEqual(results[0]["score"], 90.0)

    def test_search_books_accent_insensitive_ocr_noise(self):
        # Giả lập Tesseract mất dấu tiếng Việt
        results = search_module.search_books(
            ["nha gia kim", "paulo coelho"],
            raw_text="NHA GIA KIM\nPAULO COELHO",
            top_k=3,
        )
        self.assertTrue(results)
        self.assertEqual(results[0]["book"]["id"], "BK002")

    def test_search_by_query_works_for_author_and_title(self):
        results = search_module.search_by_query("nguyễn nhật ánh", top_k=5)
        ids = {item["book"]["id"] for item in results}
        self.assertIn("BK005", ids)
        self.assertIn("BK006", ids)


class TestPipeline(unittest.TestCase):
    def test_process_book_cover_end_to_end_with_injected_stages(self):
        png_bytes = _make_png_bytes()
        mock_ocr = lambda img: {
            "text": "ROSIE NGUYỄN\nTUỔI TRẺ\nĐÁNG GIÁ BAO NHIÊU",
            "confidence": 91.5,
        }
        mock_kw = lambda text, k=5: ["rosie nguyễn", "tuổi trẻ"][:k]

        out = pipeline.process_book_cover(
            png_bytes,
            top_k=3,
            k_keywords=5,
            ocr_fn=mock_ocr,
            keyword_fn=mock_kw,
        )
        self.assertEqual(out["ocr_confidence"], 91.5)
        self.assertEqual(out["keywords"], ["rosie nguyễn", "tuổi trẻ"])
        self.assertEqual(out["results"][0]["book"]["id"], "BK003")
        self.assertIn("total", out["timing_ms"])

    def test_process_book_cover_empty_ocr_returns_empty_results(self):
        out = pipeline.process_book_cover(
            _make_png_bytes(),
            ocr_fn=lambda img: "   \n ",
            keyword_fn=lambda text, k=5: ["unexpected"],
        )
        self.assertEqual(out["ocr_text"], "")
        self.assertEqual(out["keywords"], [])
        self.assertEqual(out["results"], [])


class _DummySocket:
    """Giả lập socket bằng BytesIO để test HTTP handler không cần mở port."""

    def __init__(self, raw_request):
        self._rfile = io.BytesIO(raw_request)
        self.wfile = io.BytesIO()

    def makefile(self, mode, *args, **kwargs):
        if "r" in mode:
            return self._rfile
        return self.wfile

    def sendall(self, data):
        self.wfile.write(data)

    def close(self):
        pass


class TestBackendServer(unittest.TestCase):
    def _send_http(self, method, path, body=b"", headers=None):
        def fake_scan(image_bytes, top_k=5, k_keywords=5, books=None):
            return pipeline.process_book_cover(
                image_bytes,
                top_k=top_k,
                k_keywords=k_keywords,
                books=books,
                ocr_fn=lambda _: "JAMES CLEAR\nATOMIC HABITS",
                keyword_fn=lambda _, k=5: ["james clear", "atomic habits"][:k],
            )

        class TestHandler(server.BookSearchHandler):
            scan_fn = staticmethod(fake_scan)

            def log_message(self, format, *args):
                pass

        hdrs = dict(headers or {})
        if body and "Content-Length" not in hdrs:
            hdrs["Content-Length"] = str(len(body))
        header_lines = "".join(f"{k}: {v}\r\n" for k, v in hdrs.items())
        raw_req = f"{method} {path} HTTP/1.1\r\nHost: localhost\r\n{header_lines}\r\n".encode(
            "utf-8"
        ) + body

        sock = _DummySocket(raw_req)
        TestHandler(sock, ("127.0.0.1", 12345), None)
        raw_resp = sock.wfile.getvalue()
        head, _, resp_body = raw_resp.partition(b"\r\n\r\n")
        status_code = int(head.splitlines()[0].split()[1])
        return status_code, json.loads(resp_body.decode("utf-8"))

    def test_health_and_books_endpoints(self):
        status, data = self._send_http("GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(data, {"status": "ok"})

        status, data = self._send_http("GET", "/books")
        self.assertEqual(status, 200)
        self.assertGreaterEqual(data["total"], 10)

    def test_search_endpoint(self):
        q = urllib.parse.quote("cây cam ngọt")
        status, data = self._send_http("GET", f"/search?q={q}&top_k=2")
        self.assertEqual(status, 200)
        self.assertEqual(data["results"][0]["book"]["id"], "BK004")

    def test_scan_endpoint_json_base64(self):
        b64 = base64.b64encode(_make_png_bytes()).decode("ascii")
        payload = json.dumps(
            {"image_base64": f"data:image/png;base64,{b64}", "top_k": 2}
        ).encode("utf-8")
        status, data = self._send_http(
            "POST",
            "/scan",
            body=payload,
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(data["results"][0]["book"]["id"], "BK009")

    def test_scan_endpoint_multipart_form_data(self):
        boundary = "----TestBoundary12345"
        png = _make_png_bytes()
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="cover.png"\r\n'
            f"Content-Type: image/png\r\n\r\n"
        ).encode("utf-8") + png + (
            f"\r\n--{boundary}\r\n"
            f'Content-Disposition: form-data; name="top_k"\r\n\r\n2\r\n'
            f"--{boundary}--\r\n"
        ).encode("utf-8")

        status, data = self._send_http(
            "POST",
            "/scan",
            body=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(data["keywords"], ["james clear", "atomic habits"])
        self.assertEqual(data["results"][0]["book"]["id"], "BK009")


if __name__ == "__main__":
    unittest.main()
