FROM python:3.11-slim

WORKDIR /app

# Устанавливаем системные зависимости
RUN apt-get update && apt-get install -y \
    libsndfile1 \
    ffmpeg \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Копируем и устанавливаем основные зависимости
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Явно доустанавливаем FastAPI и Uvicorn (на случай проблем с requirements)
RUN pip install --no-cache-dir fastapi uvicorn[standard] python-multipart joblib

# Копируем весь проект
COPY . .

# Добавляем пути в PYTHONPATH
ENV PYTHONPATH=/app

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]