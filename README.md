# U-Net Satellite Inference API

Dockerized FastAPI service that classifies crops from multi-temporal satellite imagery with a trained U-Net.

It takes monthly Sentinel-1/Sentinel-2 composites for a site, runs overlapping tile-based U-Net inference with Hann-window blending, removes small noisy patches, and returns classified GeoTIFFs you can download through the API.

## Architecture

```
┌────────────────┐       ┌────────────────────────┐       ┌──────────────────┐
│  Monthly       │       │  FastAPI               │       │  Classified      │
│  composites    │──────▶│  POST /predict/{site}  │──────▶│  GeoTIFFs        │
│  (GeoTIFF)     │       │  U-Net, 128 px tiles,  │       │  raw + cleaned   │
│  one folder    │       │  stride 64, Hann blend │       │  GET /outputs/…  │
│  per site      │       └────────────────────────┘       └──────────────────┘
└────────────────┘
```

## Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| GET | `/sites` | Sites found in the data folder |
| GET | `/model-info` | Tile size, months, bands and classes |
| POST | `/predict/{site}` | Classify a site; returns class pixel counts and download links |
| GET | `/outputs/{site}/raw` | Download the raw classified GeoTIFF |
| GET | `/outputs/{site}/clean` | Download the post-processed GeoTIFF |

Interactive documentation is at `http://localhost:8000/docs` once the service runs.

## Model weights and sample data

- Trained model and normalisation parameters: [huggingface.co/reggieoo/unet-crop-classification](https://huggingface.co/reggieoo/unet-crop-classification)
- Monthly composites for four sites in Manitoba: [Google Drive](https://drive.google.com/drive/folders/1871zXvwx9pVp5PugQEhe61naBnxT68ja?usp=share_link)

## Quick start

Put the model files and site folders in one data folder:

```
data/
├── unet_model.keras
├── unet_norm_params.json
├── Pembina/
│   ├── Pembina_composite_2024_5.tif
│   ├── ...
│   └── Pembina_composite_2024_9.tif
├── Sheridan/
├── Morris/
└── Rose/
```

Any sub-folder with one `*_composite_<year>_<month>.tif` file for each month from May to September is picked up as a site, so new areas need no code changes.

```bash
docker build -t unet-api .
docker run -p 8000:8000 -v /path/to/data:/data unet-api

curl http://localhost:8000/sites
curl -X POST http://localhost:8000/predict/Pembina
curl -o pembina_clean.tif http://localhost:8000/outputs/Pembina/clean
```

### Configuration

| Variable | Default | Meaning |
|----------|---------|---------|
| `DATA_DIR` | `/data` | Folder with the model, normalisation file and site folders |
| `OUTPUT_DIR` | `$DATA_DIR/outputs` | Where classified maps are written |
| `MODEL_PATH` | `$DATA_DIR/unet_model.keras` | Trained model |
| `NORM_PATH` | `$DATA_DIR/unet_norm_params.json` | Per-band mean and standard deviation |

Without Docker:

```bash
pip install -r requirements.txt
DATA_DIR=/path/to/data uvicorn api:app --port 8000
```

## Output

For each site, two GeoTIFFs in `outputs/<site>/`, with the same grid and CRS as the input:

- `UNet_<site>_Classified.tif`: pixel-wise classification
- `UNet_<site>_Classified_Clean.tif`: patches smaller than 50 pixels reassigned to the most common class around them

| ID | Class |
|----|-------|
| 0 | NoData |
| 1 | Cereals |
| 2 | Canola |
| 3 | Soybeans |
| 4 | Corn |

## Technical details

- **Model:** U-Net (TensorFlow/Keras)
- **Input:** 5 monthly composites (May–September) × 17 bands = 85 channels, normalised with the training mean and standard deviation
- **Tiling:** 128 × 128 tiles with stride 64; edge tiles are padded, so any image size works
- **Blending:** class probabilities weighted with a 2-D Hann window to remove tile-boundary artefacts
- **NoData:** a pixel with a missing value in any band or month is set to 0
- **Post-processing:** connected patches under 50 pixels get the most common class within 3 pixels of the patch; each patch is handled only inside its bounding box

## Tests

The tests use small synthetic GeoTIFFs and a stand-in model, so they need no TensorFlow and no real data:

```bash
pip install -r requirements-dev.txt
pytest
```

They cover site discovery, prediction and download through the API, images smaller than one tile, NoData handling, and a check that the post-processing gives the same result as the original implementation. GitHub Actions runs them on every push, then builds the Docker image.

## Files

| File | Description |
|------|-------------|
| `api.py` | FastAPI endpoints |
| `unet_inference.py` | Site discovery, tiled inference, blending and post-processing |
| `tests/test_api.py` | API and post-processing tests |
| `Dockerfile` | Container image |
| `requirements.txt` / `requirements-dev.txt` | Runtime and test dependencies |
