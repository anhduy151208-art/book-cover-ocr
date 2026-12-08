# -*- coding: utf-8 -*-
"""Unit tests cho ocr_module.py (bản tối ưu)."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

import ocr_module


class TestOcrModule(unittest.TestCase):
    def setUp(self):
        ocr_module.clear_cache()

    def test_clean_ocr_text_preserves_lines_removes_symbol_noise_and_normalizes_nfc(self):
        nfd_text = "Đa\u0306\u0301c   Nhân\tTâm \n| _ ~\n\n  DALE   CARNEGIE \x0c\u200b"
        cleaned = ocr_module.clean_ocr_text(nfd_text)
        self.assertEqual(cleaned, "Đắc Nhân Tâm\nDALE CARNEGIE")

    def test_load_image_unicode_path_and_bytes(self):
        img = Image.new("RGB", (120, 80), color=(255, 255, 255))
        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = Path(tmpdir) / "bìa_sách_đắc_nhân_tâm.png"
            img.save(img_path)

            arr_from_path = ocr_module.load_image(img_path)
            self.assertEqual(arr_from_path.shape, (80, 120, 3))

            arr_from_bytes = ocr_module.load_image(img_path.read_bytes())
            self.assertEqual(arr_from_bytes.shape, (80, 120, 3))

    def test_load_image_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            ocr_module.load_image("khong_ton_tai_12345.jpg")

    def test_preprocess_image_upscales_small_and_downscales_large(self):
        small_rgb = np.full((100, 200, 3), 200, dtype=np.uint8)
        up = ocr_module.preprocess_image(small_rgb, min_width=1000, max_width=1600)
        # Scale cap = 3.0 -> 200*3 = 600, cộng 12px viền mỗi bên = 624
        self.assertEqual(up.ndim, 2)
        self.assertEqual(up.shape, (324, 624))

        large_rgb = np.full((4000, 3200, 3), 200, dtype=np.uint8)
        down = ocr_module.preprocess_image(large_rgb, min_width=1000, max_width=1600)
        # 3200 -> 1600 (0.5x), 4000 -> 2000, cộng 12px viền mỗi bên
        self.assertEqual(down.shape, (2024, 1624))

    def test_extract_text_single_pass_high_confidence_and_cache(self):
        mock_tess = MagicMock()
        mock_tess.Output.DICT = "dict"
        mock_tess.image_to_data.return_value = {
            "text": ["DALE", "CARNEGIE", "ĐẮC", "NHÂN", "TÂM"],
            "conf": ["92", "91", "95", "90", "88"],
            "block_num": [1, 1, 1, 1, 1],
            "par_num": [1, 1, 1, 1, 1],
            "line_num": [1, 1, 2, 3, 4],
        }

        img = np.full((200, 400, 3), 220, dtype=np.uint8)
        with patch("ocr_module._get_pytesseract", return_value=mock_tess):
            first = ocr_module.extract_text(img)
            second = ocr_module.extract_text(img)

        self.assertEqual(first, "DALE CARNEGIE\nĐẮC\nNHÂN\nTÂM")
        self.assertEqual(second, first)
        # Lần gọi thứ hai lấy từ cache, Tesseract chỉ chạy đúng 1 lần
        self.assertEqual(mock_tess.image_to_data.call_count, 1)

    def test_smart_retry_recovers_dark_cover_when_first_pass_weak(self):
        mock_tess = MagicMock()
        mock_tess.Output.DICT = "dict"

        weak_pass = {
            "text": ["~"],
            "conf": ["30"],
            "block_num": [1],
            "par_num": [1],
            "line_num": [1],
        }
        strong_inverted_pass = {
            "text": ["NHÀ", "GIẢ", "KIM", "PAULO", "COELHO"],
            "conf": ["91", "89", "92", "90", "88"],
            "block_num": [1, 1, 1, 1, 1],
            "par_num": [1, 1, 1, 1, 1],
            "line_num": [1, 1, 1, 2, 2],
        }
        mock_tess.image_to_data.side_effect = [weak_pass, strong_inverted_pass, weak_pass, weak_pass]

        # Ảnh nền tối (median < 110)
        dark_img = np.full((200, 400, 3), 30, dtype=np.uint8)
        with patch("ocr_module._get_pytesseract", return_value=mock_tess):
            res = ocr_module.extract_text_with_confidence(dark_img, smart_retry=True)

        self.assertEqual(res["text"], "NHÀ GIẢ KIM\nPAULO COELHO")
        self.assertGreaterEqual(res["confidence"], 89.0)
        self.assertGreater(mock_tess.image_to_data.call_count, 1)

    def test_extract_text_batch_preserves_order(self):
        mock_tess = MagicMock()
        mock_tess.Output.DICT = "dict"
        mock_tess.image_to_data.side_effect = [
            {
                "text": ["SÁCH", "MỘT"],
                "conf": ["90", "90"],
                "block_num": [1, 1],
                "par_num": [1, 1],
                "line_num": [1, 1],
            },
            {
                "text": ["SÁCH", "HAI"],
                "conf": ["92", "92"],
                "block_num": [1, 1],
                "par_num": [1, 1],
                "line_num": [1, 1],
            },
        ]

        imgs = [
            np.full((200, 400, 3), 210, dtype=np.uint8),
            np.full((200, 400, 3), 230, dtype=np.uint8),
        ]
        with patch("ocr_module._get_pytesseract", return_value=mock_tess):
            results = ocr_module.extract_text_batch(imgs, max_workers=1)

        self.assertEqual(results, ["SÁCH MỘT", "SÁCH HAI"])


if __name__ == "__main__":
    unittest.main()
