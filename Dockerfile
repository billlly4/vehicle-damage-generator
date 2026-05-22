FROM python:3.11-slim

WORKDIR /app

# Install deps first (layer cache — only re-runs if requirements.txt changes)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source
COPY . .

# Default: run the full pipeline
CMD ["python", "pipeline.py"]
