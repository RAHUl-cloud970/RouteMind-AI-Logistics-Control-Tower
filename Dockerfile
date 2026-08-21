# 1. Use Python image
FROM python:3.10-slim

# 2. Set working directory
WORKDIR /app

# 3. Install necessary system tools
RUN apt-get update && apt-get install -y git && rm -rf /var/lib/apt/lists/*

# 4. Copy and install requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy all code
COPY . .

# 6. Expose port (FastAPI default port)
EXPOSE 8000

# 7. Command to start the server
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]