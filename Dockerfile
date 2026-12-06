# One image for all three services (API, Streamlit UI, refresh job); docker-compose.yml picks the command.
# The knowledge base (processed/, vector_db/) and the database (storage/) are mounted as volumes, not baked in.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/.cache/huggingface

# libgomp1: faiss/torch on CPU. libgl1 + libglib2.0-0: OpenCV, used by the OCR step of the refresh job.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU wheels by default (small, works everywhere). For a CUDA host build with
#   --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu124
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ARG INSTALL_OCR=1
COPY requirements-prod.txt requirements-ocr.txt ./
RUN pip install --extra-index-url "${TORCH_INDEX}" -r requirements-prod.txt \
    && if [ "${INSTALL_OCR}" = "1" ]; then pip install --extra-index-url "${TORCH_INDEX}" -r requirements-ocr.txt; fi

RUN useradd --create-home --uid 10001 assistant
COPY --chown=assistant:assistant . .
RUN mkdir -p processed vector_db storage data .cache \
    && chown -R assistant:assistant processed vector_db storage data .cache
USER assistant

EXPOSE 8000 8501

# Default: the API. One worker loads the models once; scale with more containers behind the proxy.
# Client IPs come from X-Forwarded-For only when TRUST_PROXY_HEADERS=true (set it behind your proxy).
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-server-header"]
