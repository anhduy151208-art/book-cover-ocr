# -*- coding: utf-8 -*-
"""
keyword_module.py

Module trích từ khóa từ text OCR của bìa sách, để ghép vào App.
Tool: underthesea, theo cách của Duy (gán nhãn từ loại bằng pos_tag, gom các danh từ
liền nhau thành cụm, xếp theo tần suất). Cách này cho điểm Keyword F1 khớp nguyên cụm
cao nhất trong thí nghiệm trên 30 text bìa sách.

Cài đặt:
    pip install underthesea

Cách dùng:
    from keyword_module import extract_keywords
    extract_keywords("DALE CARNEGIE\\nĐẮC\\nNHÂN\\nTÂM", k=5)

Lưu ý:
- Lần gọi pos_tag đầu tiên underthesea tải model của nó, nên cần có mạng và chậm hơn các lần sau.
- Kết quả là danh sách cụm đã chuẩn hóa (chữ thường, "&" thành "và", bỏ dấu câu),
  xếp từ quan trọng nhất đến ít quan trọng nhất.
"""

import re
import unicodedata
from collections import Counter

NOUN_TAGS = ("N", "Np", "Nc", "Ny")  # nhãn từ loại danh từ của underthesea


def normalize(s):
    """Chuẩn hóa giống bước chấm điểm: chữ thường, "&" thành "và", bỏ dấu câu, gộp khoảng trắng."""
    s = unicodedata.normalize("NFC", str(s)).lower()
    s = s.replace("&", " và ").replace("_", " ")
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def noun_phrases_by_frequency(tagged):
    """Gom các từ danh từ liền nhau thành cụm, xếp theo số lần xuất hiện.

    tagged là danh sách (từ, nhãn). Nhãn khác danh từ sẽ ngắt cụm.
    Các cụm có số lần bằng nhau giữ thứ tự xuất hiện đầu tiên.
    """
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
    for line in text.splitlines():  # gán nhãn từng dòng để cụm không nối qua dòng
        if line.strip():
            tagged.extend(pos_tag(line))
            tagged.append(("", "O"))

    result = []
    for phrase in noun_phrases_by_frequency(tagged):
        p = normalize(phrase)
        if p and p not in result:
            result.append(p)
    return result[:k]


if __name__ == "__main__":
    demo = "DALE CARNEGIE\nĐẮC\nNHÂN\nTÂM\nHow to Win Friends\n& Influence People"
    print(extract_keywords(demo, k=5))
