FROM python:3.11-slim

WORKDIR /app

# System deps for spaCy
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ && \
    rm -rf /var/lib/apt/lists/*

# Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download NLTK data inside image
RUN python -c "\
import ssl, nltk; \
ssl._create_default_https_context = ssl._create_unverified_context; \
nltk.download('stopwords'); \
nltk.download('wordnet'); \
nltk.download('omw-1.4')"

# Copy app code and pre-trained artifacts
COPY app/ app/
COPY model_artifacts/ model_artifacts/

ENV PORT=8080

CMD ["gunicorn", "--bind", "0.0.0.0:8080", "--workers", "1", "--timeout", "120", "app.main:app"]
