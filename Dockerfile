# Build: docker build -t ai-pr-cost-guard-finops .
# Run: docker run -i --rm ai-pr-cost-guard-finops
FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md LICENSE cost_guard.py ./
COPY cost_guard_ext ./cost_guard_ext
RUN pip install --no-cache-dir .
USER 65534:65534
ENTRYPOINT ["python", "-m", "cost_guard_ext.mcp_finops_server"]
