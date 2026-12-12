FROM python:3.14-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY data/cs-train ./data/cs-train
COPY data/cs-production ./data/cs-production
COPY solution-guidance ./solution-guidance

WORKDIR /app/solution-guidance
EXPOSE 8080
CMD ["python", "app.py"]
