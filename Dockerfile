FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir . && useradd -m app && mkdir /data && chown app /data
USER app
# Safe to expose as it stands: visitors can look but not upload, review or spend.
# Unset VOUCHLENS_READ_ONLY only behind a login.
ENV VOUCHLENS_READ_ONLY=1
EXPOSE 8000
CMD ["vouchlens", "--data", "/data", "demo", "--host", "0.0.0.0"]
