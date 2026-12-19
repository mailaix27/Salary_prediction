FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Python environment settings
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Copy requirements
COPY requirement.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirement.txt

# Copy dataset
COPY data.csv .

# Copy model training code
COPY model/ ./model/

# Copy REST API code
COPY api/ ./api/

# Train the model
WORKDIR /app/model

RUN python train.py

# Switch working directory
WORKDIR /app

# Create non-root user
RUN useradd --create-home student && \
    chown -R student:student /app

USER student

# Expose API port
EXPOSE 8000

# Start REST API
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
