# syntax=docker/dockerfile:1
FROM python:3.12-slim

WORKDIR /app

# No system build dependencies. That is the whole reason pymssql was chosen over
# pyodbc: pyodbc would need the Microsoft apt repository, msodbcsql18 and
# unixodbc-dev installed here, adding minutes to every build and a signing-key
# step that breaks whenever Microsoft rotates it. pymssql ships wheels with a
# statically linked FreeTDS that already speaks TLS, and every other dependency
# has a manylinux wheel.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY beacon/ ./beacon/
COPY scripts/ ./scripts/

# Non-root: Container Apps does not require it, but there is no reason for a
# process that only reads a database and renders HTML to run as root.
RUN useradd --create-home --uid 10001 beacon && chown -R beacon:beacon /app
USER beacon

EXPOSE 8000

# Container Apps injects PORT; default to 8000 for plain `docker run`.
ENV PORT=8000 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# Single worker on purpose. Container Apps scales by adding replicas, so extra
# in-container workers would multiply connections to a 0.5-vCore serverless
# database without adding throughput -- and each idle connection is one more
# thing keeping it awake and burning the free vCore grant.
CMD ["sh", "-c", "uvicorn beacon.api.main:app --host 0.0.0.0 --port ${PORT}"]
