FROM python:3.15-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

# CPU-only PyTorch first: the default Linux wheel pulls ~2.5 GB of CUDA libraries the demo never uses.
COPY requirements.txt requirements-reranker.txt ./
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu torch \
    && pip install -r requirements-reranker.txt

COPY . .

# The reranker weights (~2 GB) download on first use into HF_HOME; docker-compose.yml mounts a volume there.
ENTRYPOINT ["python", "incident_agent_langgraph.py"]
