FROM python:3.13-slim

WORKDIR /service
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

COPY ml/requirements.txt ml/requirements.txt
RUN python -m pip install --no-cache-dir \
    -r ml/requirements.txt "cloudpickle==3.1.3" \
    && useradd --create-home appuser

COPY ml/ ml/
COPY app/main.py app/index.html app/
ARG GIT_SHA=unknown
ENV GIT_SHA=$GIT_SHA

USER appuser
EXPOSE 8000

CMD ["sh", "-c", "exec python -m uvicorn app.main:app --host 0.0.0.0 --port \"${PORT:-8000}\" --no-access-log"]