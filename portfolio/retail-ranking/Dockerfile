FROM python:3.12-slim
WORKDIR /app
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY api.py ranking.py experiments.py ./
USER 10001
EXPOSE 8000
CMD ["python","-m","uvicorn","api:app","--host","0.0.0.0","--port","8000"]
