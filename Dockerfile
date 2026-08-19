# FastAPI backend container for AgentScope.
# Python version matches the locally verified interpreter (scope/pyvenv.cfg: 3.12.3).

FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy only the application files the FastAPI service imports:
# api/ (app + routes), agent/ (config + graph used by /evaluate via main.py),
# detectors/ (used by /score), database.py + models.py (SQLAlchemy layer),
# ingest.py (used by /evaluate and /ingest), main.py (run_query, used by /evaluate).
COPY api/ api/
COPY agent/ agent/
COPY detectors/ detectors/
COPY database.py models.py ingest.py main.py ./

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
