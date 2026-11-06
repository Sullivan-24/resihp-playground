# ResiHP Playground: React frontend + FastAPI backend in one image.
# Hugging Face Spaces (Docker SDK) runs it as uid 1000 and routes traffic to port 7860.
#   docker build -t resihp-playground . && docker run -p 7860:7860 resihp-playground

FROM node:20-slim AS frontend
WORKDIR /src
COPY webapp/frontend/package.json webapp/frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY webapp/frontend/ ./
RUN npm run build

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    RESIM_WORKERS=2
RUN useradd --create-home --uid 1000 user
WORKDIR /home/user/app

# Dependencies come from pyproject.toml (core + "web" extra), installed before the sources for layer caching.
COPY pyproject.toml ./
RUN python -c "import tomllib; p = tomllib.load(open('pyproject.toml', 'rb'))['project']; \
print('\n'.join(p['dependencies'] + p['optional-dependencies']['web']))" > /tmp/requirements.txt \
 && pip install -r /tmp/requirements.txt

COPY resim/ resim/
COPY webapp/__init__.py webapp/
COPY webapp/backend/ webapp/backend/
COPY --from=frontend /src/dist webapp/frontend/dist

# Every preset is simulated once at build time, so the shipped scenarios load instantly.
RUN python -m webapp.backend.precompute && chown -R user:user /home/user/app

USER user
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/api/health', timeout=4)"
CMD ["uvicorn", "webapp.backend.app:app", "--host", "0.0.0.0", "--port", "7860", "--proxy-headers", "--forwarded-allow-ips", "*"]
