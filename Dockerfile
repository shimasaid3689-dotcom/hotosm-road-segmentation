# syntax=docker/dockerfile:1
#
# CPU-only image. It is enough to run the tests, the vectoriser and a small
# smoke training run; training the competition models needs a GPU and happens
# on Kaggle (see the README).

FROM python:3.11-slim AS base

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt requirements-dev.txt ./
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && /opt/venv/bin/pip install -r requirements.txt


# `docker build --target test .` lints and runs the whole suite inside the image.
FROM base AS test

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/app/src \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN /opt/venv/bin/pip install -r requirements-dev.txt

COPY pyproject.toml README.md ./
COPY src ./src
COPY tests ./tests
COPY tools ./tools
COPY train_unet_r101_seed42.py train_unet_r101_seed7.py ./

RUN ruff check . && python -m pytest


FROM python:3.11-slim AS runtime

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/app/src \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY --from=base /opt/venv /opt/venv
RUN useradd --create-home --uid 10001 roads

WORKDIR /app
COPY --chown=roads:roads pyproject.toml README.md ./
COPY --chown=roads:roads src ./src

USER roads

ENTRYPOINT ["python", "-m", "roads"]
CMD ["--help"]
