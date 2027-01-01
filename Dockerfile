# The web service.   Build: docker build -t sim-agent .
# Run with your own model server:  docker run -p 8000:8000 -v runs:/data -e SIM_AGENT_BASE_URL=http://<host>:<port> -e SIM_AGENT_MODEL=<name> sim-agent
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends g++ git && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir . \
 && g++ -O2 -std=c++17 -Wall -Wextra -Werror -o /usr/local/bin/transfer_matrix src/sim_agent/transfer_matrix.cpp
ENV SIM_AGENT_TMM=/usr/local/bin/transfer_matrix SIM_AGENT_DB=/data/runs.sqlite
RUN useradd --create-home app && mkdir /data && chown app /data
USER app
EXPOSE 8000
CMD ["uvicorn", "sim_agent.service:app", "--host", "0.0.0.0", "--port", "8000"]
