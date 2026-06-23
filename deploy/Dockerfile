FROM python:3.11-slim

# tc (traffic control) for network emulation, curl for healthchecks
RUN apt-get update && \
    apt-get install -y --no-install-recommends iproute2 curl && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY src /app/src
COPY scripts /app/scripts

RUN chmod +x /app/scripts/*.sh /app/src/server/supervisor.sh

ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app/src

# Default command is overridden per-service in docker-compose.yml
CMD ["python3", "/app/src/server/server.py"]
