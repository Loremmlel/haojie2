FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY main.py startup.sh ./
USER 65532:65532
CMD ["gunicorn", "--no-control-socket", "--bind=0.0.0.0:8080", "--timeout=120", "--threads=4", "main:application"]
