# EmION-RPi Swarm Control Center — container deployment (laptop/server/Jetson)
#
#   docker build -t emion-swarm .
#   docker run -p 8000:8000 -v emion_data:/data emion-swarm
#
# Note: the agents on the Raspberry Pis are NOT containerized — they are
# deployed over SSH by this control center. The container needs network
# reachability to the Pis (use --network host on Linux for subnet scanning).

FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app

# dependency layer (cached until pyproject/uv.lock change)
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-dev

# project layer
COPY control_center ./control_center
COPY node_agent ./node_agent
COPY README.md ./
RUN uv sync --frozen --no-dev

# runtime state (swarm key, fleet, models) lives on a volume
ENV EMION_RPI_HOME=/data
VOLUME /data

EXPOSE 8000
CMD ["uv", "run", "--no-sync", "emion-swarm", "--no-browser", "--host", "0.0.0.0", "--port", "8000"]
