FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Install dependencies
COPY ./requirement.txt ./requirement.txt

RUN pip install --no-cache-dir -r requirement.txt

# Copy UI application
COPY app.py ./

# Create non-root user
RUN useradd --create-home test && \
    chown -R test:test /app

USER test

# Streamlit port
EXPOSE 8501

# Start Streamlit
CMD ["streamlit", "run", "app.py", \
     "--server.address=0.0.0.0", \
     "--server.port=8501", \
     "--server.headless=true"]
