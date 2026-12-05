FROM python:3.13-slim
WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY api.py .
# The forecast store is mounted at run time (docker run -v ...)
ENV FORECAST_DB=/data/forecasts.db
# Run as a normal user, not as root
RUN useradd --create-home app
USER app
EXPOSE 8000
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
