FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY orderpulse ./orderpulse
RUN pip install --no-cache-dir -e ".[llm]"
RUN useradd --create-home app && mkdir -p artifacts && chown app artifacts
USER app
EXPOSE 8000
CMD ["python", "-m", "orderpulse", "serve", "--host", "0.0.0.0"]
