FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

# CPU-only PyTorch keeps the image small; the LLM runs in the ollama container
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY scripts/ scripts/
COPY app.py start.sh ./
RUN chmod +x start.sh

EXPOSE 8501
CMD ["./start.sh"]