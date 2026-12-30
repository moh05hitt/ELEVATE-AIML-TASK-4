FROM python:3.10-slim
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir -r requirements.txt
EXPOSE 10000
CMD ["sh", "-c", "uvicorn app:app --host 127.0.0.1 --port 8000 & streamlit run frontend.py --server.port ${PORT:-10000} --server.address 0.0.0.0"]
