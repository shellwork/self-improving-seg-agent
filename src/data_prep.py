"""Extract a subset of BlastoSPIM 1.0 volumes, downsample XY by 2, and save as npz.

Usage:
  python src/data_prep.py --split train --names F11_065 ...  (from remote train zip)
  python src/data_prep.py --split sel  --zip data/raw/BlastoSPIM1_val.zip --names ...
"""
from __future__ import annotations

import argparse
import io
import os
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRAIN_URL = "https://blastospim.flatironinstitute.org/sample/BlastoSPIM1_train.zip"
XY_FACTOR = 2
SPACING_RAW = (2.0, 0.208, 0.208)  # z, y, x microns (BlastoSPIM paper)


def downsample(img: np.ndarray, gt: np.ndarray):
    z, y, x = img.shape
    y2, x2 = y // XY_FACTOR * XY_FACTOR, x // XY_FACTOR * XY_FACTOR
    img = img[:, :y2, :x2].astype(np.float32)
    img = img.reshape(z, y2 // XY_FACTOR, XY_FACTOR, x2 // XY_FACTOR, XY_FACTOR).mean((2, 4))
    gt = gt[:, : y2: XY_FACTOR, : x2: XY_FACTOR]
    return img.astype(np.uint16), gt.astype(np.uint16)


def member_names(name: str):
    return (f"{name}/images/{name}_image_0001.npy", f"{name}/masks/{name}_masks_0001.npy")


def save(split: str, name: str, img: np.ndarray, gt: np.ndarray):
    out = ROOT / "data" / "vols" / split
    out.mkdir(parents=True, exist_ok=True)
    img, gt = downsample(img, gt)
    spacing = (SPACING_RAW[0], SPACING_RAW[1] * XY_FACTOR, SPACING_RAW[2] * XY_FACTOR)
    np.savez_compressed(out / f"{name}.npz", image=img, gt=gt, spacing=np.array(spacing))
    print(split, name, img.shape, int(len(np.unique(gt)) - 1), "nuclei", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--zip", default=None, help="local zip; default = remote train zip")
    ap.add_argument("--names", nargs="+", required=True)
    a = ap.parse_args()
    if a.zip:
        z = zipfile.ZipFile(a.zip)
    else:
        from remotezip import RemoteZip
        z = RemoteZip(TRAIN_URL)
    for n in a.names:
        if (ROOT / "data" / "vols" / a.split / f"{n}.npz").exists():
            continue
        im_name, m_name = member_names(n)
        img = np.load(io.BytesIO(z.read(im_name)))
        gt = np.load(io.BytesIO(z.read(m_name)))
        save(a.split, n, img, gt)


if __name__ == "__main__":
    main()
