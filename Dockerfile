FROM --platform=amd64 python:3.10.18-slim

ENV PIP_DISABLE_PIP_VERSION_CHECK=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    curl \
    git \
    zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements.txt

RUN rm -rf /tmp/* ~/.cache/* /root/.cache/* /opt/miniconda3/ 2>/dev/null || true

RUN pip install --no-cache-dir --only-binary=:all: \
    torch==2.9.1 \
    --extra-index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir \
    "langchain-core<2.0"


RUN useradd --create-home --shell /bin/bash app
COPY . .
USER app

HEALTHCHECK --interval=30s --timeout=10s --retries=5 --start-period=600s \
    CMD curl -f http://localhost:8090/health || exit 1

EXPOSE 8090

CMD ["tail", "-f", "/dev/null"]