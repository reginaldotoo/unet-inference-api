import os

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

import UNet_Inference as inf

app = FastAPI(title='U-Net Geospatial Inference API')


@app.get('/health')
def health():
    return {'status': 'ok'}


@app.get('/sites')
def sites():
    return {'sites': sorted(inf.get_sites())}


@app.get('/model-info')
def model_info():
    return {
        'model': 'U-Net (TensorFlow/Keras)',
        'input_tile_size': f'{inf.TILE_SIZE}x{inf.TILE_SIZE}',
        'inference_stride': inf.INFER_STRIDE,
        'months': inf.MONTHS,
        'bands_per_month': inf.NUM_BANDS,
        'classes': inf.CLASS_NAMES,
    }


@app.post('/predict/{site_name}')
def predict(site_name: str):
    """Classify a site. Runs in FastAPI's thread pool, so other requests are still answered."""
    try:
        result = inf.run_inference(site_name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc.args[0]))
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    result['download'] = {kind: f'/outputs/{site_name}/{kind}' for kind in ('raw', 'clean')}
    return result


@app.get('/outputs/{site_name}/{kind}')
def download(site_name: str, kind: str):
    """Download a classified GeoTIFF produced by /predict ('raw' or 'clean')."""
    if site_name not in inf.get_sites():
        raise HTTPException(status_code=404, detail=f"Unknown site '{site_name}'")
    suffix = {'raw': 'Classified', 'clean': 'Classified_Clean'}.get(kind)
    if suffix is None:
        raise HTTPException(status_code=404, detail="kind must be 'raw' or 'clean'")
    path = os.path.join(inf.output_dir(), site_name, f'UNet_{site_name}_{suffix}.tif')
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail='Not classified yet: call POST /predict first')
    return FileResponse(path, media_type='image/tiff', filename=os.path.basename(path))
