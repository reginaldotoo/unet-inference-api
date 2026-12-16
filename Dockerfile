FROM python:3.10-slim

WORKDIR /app

# rasterio wheels bundle GDAL; libexpat1 is the one system library they expect on slim images
RUN apt-get update && apt-get install -y --no-install-recommends libexpat1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY api.py unet_inference.py ./

# Mount your data folder here (model, normalisation file and one folder per site)
ENV DATA_DIR=/data
EXPOSE 8000

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
