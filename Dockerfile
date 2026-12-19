# SPDX-License-Identifier: Apache-2.0
# Minimal non-root container for OMRI (Open LLM MRI) CLI, Diff v2, Atlas & CI Gate (`omri --mode check`)
FROM python:3.12-slim

ARG OMRI_INSTALL_SPEC=".[scan]"
LABEL org.opencontainers.image.title="OMRI (Open LLM MRI)" \
      org.opencontainers.image.description="Vendor-neutral mechanistic LLM MRI scanner and deterministic CI/CD policy gate" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.source="https://github.com/a-rk-on/omri"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN groupadd --system --gid 10001 omri \
 && useradd --system --uid 10001 --gid omri --create-home --home-dir /home/omri omri

WORKDIR /opt/omri
COPY pyproject.toml README.md LICENSE ./
COPY omri ./omri

RUN pip install --prefer-binary --no-cache-dir "${OMRI_INSTALL_SPEC}" \
 && mkdir -p /workspace \
 && chown -R omri:omri /workspace /home/omri

USER omri
WORKDIR /workspace

ENTRYPOINT ["omri"]
CMD ["--version"]
