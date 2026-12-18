# The web page is built with Node and only its built files reach the final image.
FROM node:24-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
WORKDIR /app
# The CPU build of torch: the default wheel brings gigabytes of CUDA.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[api,llm,embed]"
COPY data/manifest.toml ./manifest.toml
COPY docker/entrypoint.sh ./entrypoint.sh
COPY --from=web /web/dist ./web/dist
RUN useradd --create-home app && mkdir data && chown app data
USER app
# The corpus, the index and the embedding model all live in data/, so one volume keeps them.
ENV HF_HOME=/app/data/huggingface IEKA_RETRIEVAL=hybrid IEKA_STORE=data/index/qdrant
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=15m \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health')"
CMD ["sh", "entrypoint.sh"]
