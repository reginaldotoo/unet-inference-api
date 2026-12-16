"""Tests run without TensorFlow: the model is replaced by a small stand-in."""
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from fastapi.testclient import TestClient
from scipy.ndimage import label as scipy_label
from scipy.stats import mode

import unet_inference as inf
from api import app


class FakeModel:
    """Predicts class 'Canola' everywhere, and 'Corn' in the left half of each tile."""
    def predict(self, batch, verbose=0):
        n, h, w, _ = batch.shape
        out = np.zeros((n, h, w, inf.NUM_CLASSES), np.float32)
        out[..., 1] = 0.6
        out[:, :, : w // 2, 3] = 0.9
        return out


def make_site(root, name, height=150, width=200, nan_corner=True):
    folder = root / name
    folder.mkdir()
    rng = np.random.default_rng(0)
    for m in inf.MONTHS:
        data = rng.random((inf.NUM_BANDS, height, width)).astype(np.float32)
        if nan_corner:
            data[:, :5, :5] = np.nan
        profile = dict(driver='GTiff', height=height, width=width, count=inf.NUM_BANDS,
                       dtype='float32', crs='EPSG:32614',
                       transform=from_origin(600000, 5500000, 10, 10))
        with rasterio.open(folder / f'{name}_composite_2024_{m}.tif', 'w', **profile) as dst:
            dst.write(data)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv('DATA_DIR', str(tmp_path))
    make_site(tmp_path, 'Pembina')
    make_site(tmp_path, 'Tiny', height=40, width=60, nan_corner=False)   # smaller than one tile
    (tmp_path / 'Incomplete').mkdir()                                    # no composites: not a site
    norm = {'mean': np.zeros(inf.TOTAL_BANDS, np.float32), 'std': np.ones(inf.TOTAL_BANDS, np.float32)}
    monkeypatch.setattr(inf, 'load_model_and_norm', lambda: (FakeModel(), norm))
    return TestClient(app)


def test_health(client):
    assert client.get('/health').json() == {'status': 'ok'}


def test_sites_lists_only_complete_sites(client):
    r = client.get('/sites')
    assert r.status_code == 200
    assert r.json() == {'sites': ['Pembina', 'Tiny']}


def test_unknown_site_is_404(client):
    assert client.post('/predict/Nowhere').status_code == 404
    assert client.get('/outputs/Nowhere/raw').status_code == 404


@pytest.mark.parametrize('site', ['Pembina', 'Tiny'])
def test_predict_and_download(client, site):
    r = client.post(f'/predict/{site}')
    assert r.status_code == 200, r.text
    body = r.json()
    assert body['status'] == 'complete'
    for kind in ('raw', 'clean'):
        d = client.get(body['download'][kind])
        assert d.status_code == 200
        assert d.headers['content-type'] == 'image/tiff'
    with rasterio.open(body['outputs']['raw']) as src:
        out = src.read(1)
        assert src.crs.to_epsg() == 32614
    assert set(np.unique(out)) <= {0, 2, 4}
    if site == 'Pembina':
        assert (out[:5, :5] == 0).all()          # nodata kept
        assert (out[50:, :] > 0).all()


def test_download_before_predict_is_404(client):
    assert client.get('/outputs/Pembina/clean').status_code == 404


def original_remove_small_patches(classified, min_size):
    """Reference copy of the previous implementation, to check the new one gives the same result."""
    height, width = classified.shape
    clean = classified.copy()
    for cls in range(1, inf.NUM_CLASSES + 1):
        lab, n = scipy_label(classified == cls)
        if n == 0:
            continue
        sizes = np.bincount(lab.ravel(), minlength=n + 1)
        for pid in np.where(sizes[1:] < min_size)[0] + 1:
            pm = lab == pid
            rows, cols = np.where(pm)
            r0, r1 = max(0, rows.min() - 3), min(height, rows.max() + 4)
            c0, c1 = max(0, cols.min() - 3), min(width, cols.max() + 4)
            nb = classified[r0:r1, c0:c1][(~pm[r0:r1, c0:c1]) & (classified[r0:r1, c0:c1] > 0)]
            if len(nb):
                clean[pm] = int(mode(nb, keepdims=False).mode)
    return clean


@pytest.mark.parametrize('seed', range(5))
def test_small_patch_removal_matches_previous_version(seed):
    rng = np.random.default_rng(seed)
    coarse = rng.integers(0, inf.NUM_CLASSES + 1, (12, 12))
    img = np.kron(coarse, np.ones((8, 8), int)).astype(np.uint8)       # blocky "fields"
    noise = rng.random(img.shape) < 0.03
    img[noise] = rng.integers(0, inf.NUM_CLASSES + 1, noise.sum())      # speckle
    np.testing.assert_array_equal(inf.remove_small_patches(img, 50),
                                  original_remove_small_patches(img, 50))
