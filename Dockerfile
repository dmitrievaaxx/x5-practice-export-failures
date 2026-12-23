FROM python:3.12-slim
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
# обученная модель — файлом в репозитории, сервис читает её при старте
COPY model ./model
ENV PORT=8000
# Сервис работает не от root: пользователь nobody (65534), папка для данных — его
# (том app-data в compose.yaml создаётся с её владельцем).
RUN mkdir -p /data && chown 65534:65534 /data
USER 65534:65534
# Docker сам следит, что сервис жив: GET /health должен ответить 200. curl в slim-образе нет,
# поэтому запрос делает Python.
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
