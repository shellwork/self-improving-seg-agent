"""Method B: 3D re-segmentation.
1. foreground = 2D masks & cellprob>thr, with in-plane touching-instance borders cut.
2. 3D anisotropic EDT (downsampled in XY) -> h-maxima seeds -> watershed (merges z-fragments,
   splits touching nuclei).
3. per-object intensity refinement (half-max style) to remove halo / z tails, z-trim,
   largest component, hole fill, size/contrast filters.
"""
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import h_maxima
from skimage.segmentation import watershed

PARAMS = {
    "cp_thr": 0.0,
    "h": 1.0,            # h-maxima height in microns
    "min_seed_dist": 1.2,  # microns
    "frac": 0.42,        # fraction between background and object p90 for the boundary
    "zplane_frac": 0.25,
    "min_vol_um3": 80.0,
    "rel_min_vol": 0.1,
    "min_planes": 2,
    "rel_contrast": 0.2,
}


def refine_segmentation(image, cache, spacing):
    P = PARAMS
    dz, dy, dx = [float(s) for s in spacing]
    Z, Y, X = image.shape
    masks2d = cache["masks2d"]
    cp = cache["cellprob"]
    fg0_full = (masks2d > 0) & (cp > P["cp_thr"])
    out = np.zeros((Z, Y, X), dtype=np.int32)
    if not fg0_full.any():
        return out

    zs = np.where(fg0_full.any(axis=(1, 2)))[0]
    ys = np.where(fg0_full.any(axis=(0, 2)))[0]
    xs = np.where(fg0_full.any(axis=(0, 1)))[0]
    pad = 3
    z0, z1 = max(zs[0] - pad, 0), min(zs[-1] + pad + 1, Z)
    y0, y1 = max(ys[0] - pad, 0), min(ys[-1] + pad + 1, Y)
    x0, x1 = max(xs[0] - pad, 0), min(xs[-1] + pad + 1, X)
    sl = (slice(z0, z1), slice(y0, y1), slice(x0, x1))
    fg0 = fg0_full[sl]
    lab2 = masks2d[sl]
    img = image[sl].astype(np.float32)
    cz, cy, cx = fg0.shape

    # cut borders between different 2D instances
    cut = np.zeros(fg0.shape, dtype=bool)
    a, b = lab2[:, 1:, :], lab2[:, :-1, :]
    d = (a != b) & (a > 0) & (b > 0)
    cut[:, 1:, :] |= d
    cut[:, :-1, :] |= d
    a, b = lab2[:, :, 1:], lab2[:, :, :-1]
    d = (a != b) & (a > 0) & (b > 0)
    cut[:, :, 1:] |= d
    cut[:, :, :-1] |= d
    fgc = fg0 & ~cut

    # pad to even XY
    py, px = cy % 2, cx % 2
    if py or px:
        fg0p = np.pad(fg0, ((0, 0), (0, py), (0, px)))
        fgcp = np.pad(fgc, ((0, 0), (0, py), (0, px)))
    else:
        fg0p, fgcp = fg0, fgc
    pz, pyy, pxx = fg0p.shape
    r_c = fgcp.reshape(pz, pyy // 2, 2, pxx // 2, 2)
    small_cut = r_c.all(axis=(2, 4))
    r_a = fg0p.reshape(pz, pyy // 2, 2, pxx // 2, 2)
    small_any = r_a.any(axis=(2, 4))

    dist = ndi.distance_transform_edt(
        np.pad(small_cut, ((1, 1), (0, 0), (0, 0))),
        sampling=(dz, dy * 2, dx * 2))[1:-1].astype(np.float32)
    dist = ndi.gaussian_filter(dist, sigma=(0.5, 1.0, 1.0))
    dist[~small_cut] = 0

    hm = h_maxima(dist, P["h"])
    seeds = hm.astype(bool) & (dist > P["min_seed_dist"])
    markers, n = ndi.label(seeds, structure=np.ones((3, 3, 3)))
    if n == 0:
        return out
    ws = watershed(-dist, markers, mask=small_any)
    up = np.repeat(np.repeat(ws, 2, axis=1), 2, axis=2)[:, :cy, :cx]
    lab = np.where(fg0, up, 0).astype(np.int32)

    # intensity refinement
    sm = ndi.gaussian_filter(img, sigma=(0.5, 1.0, 1.0))
    near = ndi.binary_dilation(fg0, iterations=3)
    bgv = sm[~near]
    lo = float(np.median(bgv)) if bgv.size > 100 else float(np.percentile(sm, 10))

    objs = ndi.find_objects(lab)
    cands = []
    for i, s in enumerate(objs, start=1):
        if s is None:
            continue
        m = lab[s] == i
        sub = sm[s]
        v = sub[m]
        if v.size < 10:
            continue
        hi = float(np.percentile(v, 90))
        thr = lo + P["frac"] * (hi - lo)
        keep = m & (sub >= thr)
        if not keep.any():
            continue
        area = keep.sum(axis=(1, 2))
        keep &= (area >= P["zplane_frac"] * area.max())[:, None, None]
        cc, k = ndi.label(keep)
        if k == 0:
            continue
        if k > 1:
            sizes = ndi.sum(keep, cc, index=np.arange(1, k + 1))
            keep = cc == (1 + int(np.argmax(sizes)))
        for zi in range(keep.shape[0]):
            if keep[zi].any():
                keep[zi] = ndi.binary_fill_holes(keep[zi])
        nz = int(keep.any(axis=(1, 2)).sum())
        vol = float(keep.sum()) * dz * dy * dx
        cands.append((s, keep, vol, nz, hi - lo))

    if not cands:
        return out
    vols = np.array([c[2] for c in cands])
    cons = np.array([c[4] for c in cands])
    med_v = float(np.median(vols))
    med_c = float(np.median(cons))
    res = np.zeros(fg0.shape, dtype=np.int32)
    nid = 0
    for s, keep, vol, nz, con in cands:
        if vol < P["min_vol_um3"] or vol < P["rel_min_vol"] * med_v:
            continue
        if nz < P["min_planes"]:
            continue
        if con < P["rel_contrast"] * med_c:
            continue
        nid += 1
        r = res[s]
        r[keep & (r == 0)] = nid
    out[sl] = res
    return out
