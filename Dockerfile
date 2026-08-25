# 1. Use Python image
FROM python:3.10-slim

# 2. Set working directory
WORKDIR /app

# 3. Install necessary system tools
RUN apt-get update && apt-get install -y git && rm -rf /var/lib/apt/lists/*

# 4. Copy and install requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy all code (including online_retail_II.xlsx, which must be
#    present in the build context — it's git-ignored, not docker-ignored)
COPY . .

# 6. Build the analytics DB and train the model at image build time,
#    so the container is self-contained and needs no manual setup step.
RUN python download_real_data.py && python ml_engine.py

# 7. Expose port (FastAPI default port)
EXPOSE 8000

# 8. Command to start the server
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]