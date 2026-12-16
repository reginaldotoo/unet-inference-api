"""Tile-based U-Net inference for multi-temporal crop classification.

All locations come from environment variables, so nothing is tied to one machine:

    DATA_DIR      folder with one sub-folder per site (default: /data)
    OUTPUT_DIR    where classified maps are written (default: $DATA_DIR/outputs)
    MODEL_PATH    trained Keras model (default: $DATA_DIR/unet_model.keras)
    NORM_PATH     normalisation parameters (default: $DATA_DIR/unet_norm_params.json)

A site is any sub-folder of DATA_DIR that holds one composite per month,
named ``*_composite_<year>_<month>.tif`` (months 5-9).
"""
import glob
import json
import os
import warnings

import numpy as np
import rasterio
from rasterio.windows import Window
from scipy.ndimage import find_objects
from scipy.ndimage import label as scipy_label

warnings.filterwarnings('ignore')

TILE_SIZE = 128
INFER_STRIDE = 64
MONTHS = [5, 6, 7, 8, 9]
NUM_BANDS = 17
TOTAL_BANDS = len(MONTHS) * NUM_BANDS
NUM_CLASSES = 4
CLASS_NAMES = ['Cereals', 'Canola', 'Soybeans', 'Corn']
MIN_PATCH_SIZE = 50
PATCH_SEARCH_MARGIN = 3     # pixels around a small patch used to find its replacement class
PRED_BATCH = 32
NODATA = 0


# ---------------------------------------------------------------- configuration

def data_dir():
    return os.environ.get('DATA_DIR', '/data')


def output_dir():
    return os.environ.get('OUTPUT_DIR', os.path.join(data_dir(), 'outputs'))


def model_path():
    return os.environ.get('MODEL_PATH', os.path.join(data_dir(), 'unet_model.keras'))


def norm_path():
    return os.environ.get('NORM_PATH', os.path.join(data_dir(), 'unet_norm_params.json'))


# ---------------------------------------------------------------- sites

def get_sites():
    """Return {site_name: [composite path for each month]} for every complete site in DATA_DIR."""
    sites = {}
    root = data_dir()
    if not os.path.isdir(root):
        return sites
    for name in sorted(os.listdir(root)):
        folder = os.path.join(root, name)
        if not os.path.isdir(folder) or name == os.path.basename(output_dir()):
            continue
        paths = []
        for m in MONTHS:
            hits = sorted(glob.glob(os.path.join(folder, f'*_composite_*_{m}.tif')))
            if not hits:
                break
            paths.append(hits[0])
        if len(paths) == len(MONTHS):
            sites[name] = paths
    return sites


# ---------------------------------------------------------------- model

_model = None
_norm = None


def _load_keras_model(path):
    """Import TensorFlow only when a model is actually needed (keeps tests and startup light)."""
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
    import tensorflow as tf

    # Models saved with older Keras versions carry BatchNormalization arguments
    # that newer versions reject; drop them when loading.
    original = tf.keras.layers.BatchNormalization.from_config

    @classmethod
    def from_config(cls, config):
        config = {k: v for k, v in config.items()
                  if k not in ('renorm', 'renorm_clipping', 'renorm_momentum')}
        return original(config)

    tf.keras.layers.BatchNormalization.from_config = from_config
    return tf.keras.models.load_model(path, compile=False, safe_mode=False)


def load_model_and_norm():
    global _model, _norm
    if _model is None:
        _model = _load_keras_model(model_path())
    if _norm is None:
        with open(norm_path()) as f:
            raw = json.load(f)
        _norm = {'mean': np.array(raw['mean'], dtype=np.float32),
                 'std': np.array(raw['std'], dtype=np.float32)}
        if _norm['mean'].shape != (TOTAL_BANDS,):
            raise ValueError(f'Expected {TOTAL_BANDS} normalisation values, '
                             f'found {_norm["mean"].shape[0]}')
    return _model, _norm


# ---------------------------------------------------------------- inference

def tile_positions(height, width, tile=TILE_SIZE, stride=INFER_STRIDE):
    """Overlapping tile origins that cover the whole image, also when it is smaller than a tile."""
    rows = list(range(0, max(height - tile, 0) + 1, stride))
    cols = list(range(0, max(width - tile, 0) + 1, stride))
    if rows[-1] + tile < height:
        rows.append(height - tile)
    if cols[-1] + tile < width:
        cols.append(width - tile)
    return [(r, c) for r in rows for c in cols]


def predict_probabilities(tif_paths, model, norm):
    """Hann-weighted class probabilities (H, W, C) and a nodata mask (H, W)."""
    with rasterio.open(tif_paths[0]) as src:
        height, width = src.height, src.width

    hann = np.hanning(TILE_SIZE).astype(np.float32)
    hann_2d = np.clip(np.outer(hann, hann), 0.01, None)

    prob = np.zeros((height, width, NUM_CLASSES), dtype=np.float32)
    weight = np.zeros((height, width), dtype=np.float32)
    nodata = np.zeros((height, width), dtype=bool)
    positions = tile_positions(height, width)

    srcs = [rasterio.open(p) for p in tif_paths]
    try:
        for start in range(0, len(positions), PRED_BATCH):
            batch_pos = positions[start:start + PRED_BATCH]
            batch = np.zeros((len(batch_pos), TILE_SIZE, TILE_SIZE, TOTAL_BANDS), np.float32)
            for t, (r, c) in enumerate(batch_pos):
                window = Window(c, r, TILE_SIZE, TILE_SIZE)
                tile = np.concatenate(
                    [s.read(window=window, boundless=True, fill_value=np.nan) for s in srcs],
                    axis=0).transpose(1, 2, 0).astype(np.float32)          # (T, T, bands)
                if tile.shape[-1] != TOTAL_BANDS:
                    raise ValueError(f'Expected {TOTAL_BANDS} bands over {len(MONTHS)} months, '
                                     f'found {tile.shape[-1]}')
                nan = np.isnan(tile)
                h, w = min(TILE_SIZE, height - r), min(TILE_SIZE, width - c)
                nodata[r:r + h, c:c + w] |= nan.any(-1)[:h, :w]
                tile = np.where(nan, norm['mean'], tile)
                batch[t] = (tile - norm['mean']) / norm['std']

            preds = np.asarray(model.predict(batch, verbose=0))
            for t, (r, c) in enumerate(batch_pos):
                h, w = min(TILE_SIZE, height - r), min(TILE_SIZE, width - c)
                prob[r:r + h, c:c + w] += preds[t, :h, :w] * hann_2d[:h, :w, None]
                weight[r:r + h, c:c + w] += hann_2d[:h, :w]
    finally:
        for s in srcs:
            s.close()

    weight[weight == 0] = 1
    prob /= weight[..., None]
    return prob, nodata


def remove_small_patches(classified, min_size=MIN_PATCH_SIZE, margin=PATCH_SEARCH_MARGIN):
    """Give each connected patch smaller than min_size the most common class around it.

    Neighbours are taken from the original map within `margin` pixels of the patch's
    bounding box, ignoring the patch itself and nodata. Each patch is processed only
    inside its own bounding box, so the cost grows with the number of pixels, not with
    (number of patches x image size).
    """
    clean = classified.copy()
    height, width = classified.shape
    for cls in range(1, NUM_CLASSES + 1):
        labelled, n = scipy_label(classified == cls)
        if n == 0:
            continue
        sizes = np.bincount(labelled.ravel(), minlength=n + 1)
        boxes = find_objects(labelled)
        for patch_id in np.where(sizes[1:] < min_size)[0] + 1:
            rs, cs = boxes[patch_id - 1]
            r0, r1 = max(0, rs.start - margin), min(height, rs.stop + margin)
            c0, c1 = max(0, cs.start - margin), min(width, cs.stop + margin)
            patch = labelled[r0:r1, c0:c1] == patch_id
            around = classified[r0:r1, c0:c1]
            neighbours = around[~patch & (around != NODATA)]
            if neighbours.size:
                clean[r0:r1, c0:c1][patch] = np.bincount(neighbours).argmax()
    return clean


def _write(array, profile, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with rasterio.open(path, 'w', **profile) as dst:
        dst.write(array, 1)


def run_inference(site_name, model=None, norm=None):
    sites = get_sites()
    if site_name not in sites:
        raise KeyError(f"Unknown site '{site_name}'. Available: {sorted(sites)}")
    if model is None or norm is None:
        model, norm = load_model_and_norm()

    tif_paths = sites[site_name]
    prob, nodata = predict_probabilities(tif_paths, model, norm)
    classified = (prob.argmax(-1) + 1).astype(np.uint8)
    classified[nodata] = NODATA
    del prob

    clean = remove_small_patches(classified)
    clean[nodata] = NODATA

    with rasterio.open(tif_paths[0]) as src:
        profile = src.profile.copy()
    profile.update(count=1, dtype='uint8', nodata=NODATA, compress='lzw')

    out = os.path.join(output_dir(), site_name)
    raw_path = os.path.join(out, f'UNet_{site_name}_Classified.tif')
    clean_path = os.path.join(out, f'UNet_{site_name}_Classified_Clean.tif')
    _write(classified, profile, raw_path)
    _write(clean, profile, clean_path)

    counts = np.bincount(clean[~nodata], minlength=NUM_CLASSES + 1)[1:]
    return {
        'site': site_name,
        'status': 'complete',
        'outputs': {'raw': raw_path, 'clean': clean_path},
        'pixels_per_class': {name: int(n) for name, n in zip(CLASS_NAMES, counts)},
        'classes': {'0': 'NoData', **{str(i + 1): n for i, n in enumerate(CLASS_NAMES)}},
    }


if __name__ == '__main__':
    for site in get_sites():
        print(run_inference(site))
