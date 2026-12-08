FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_THREAD_LIMIT=1 \
    GRADIO_SERVER_NAME=0.0.0.0

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Cài PyTorch CPU trước để tránh kéo gói CUDA nặng khi build Docker
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN python -c "import book_cover_ocr as bco; bco.extract_keywords('khởi động', k=1)" || true
RUN python -c "import book_cover_ocr as bco; bco.get_ocr_predictor()" || true

EXPOSE 7860
CMD ["python", "app.py"]
