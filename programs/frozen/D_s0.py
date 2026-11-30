"""program_007 = program_006 with a more conservative second-pass split.
Hypothesis: 006's split fixed merges in dense volumes (F48, F40: merge 24->13) but over-split large, textured
nuclei in F1/F22/F23 (fragment 3->24; cross-shaped cuts from internal intensity texture). Fix: only split objects
> 1.9x median volume, use a more heavily smoothed intensity term with lower weight (EDT dominates), higher
split_h, and require larger parts (>=0.35 median) so only genuine necks are cut.
"""
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import h_maxima
from skimage.segmentation import watershed

PARAMS = {
    "sigma_xy": 1.2,
    "sigma_z": 0.7,
    "cp_thr": 0.0,
    "h": 0.7,
    "edt_sigma": 1.0,
    "min_vol_um3": 60.0,
    "min_planes": 2,
    "dim_frac": 0.2,
    "int_frac": 0.3,
    "min_contrast": 1.6,
    "min_fill": 0.2,
    "img_sigma": (0.6, 1.0, 1.0),
    "grow_cp": -3.0,
    "grow_um": 2.0,
    "big_ratio": 1.9,
    "split_h": 0.2,
    "split_int_w": 0.5,
    "split_img_sigma": (0.8, 2.5, 2.5),
    "min_part_frac": 0.35,
}


def _split_big(lab, img_s, sp, P):
    ids = np.arange(1, lab.max() + 1)
    if len(ids) < 2:
        return lab
    vox = sp[0] * sp[1] * sp[2]
    vols = np.asarray(ndi.sum(np.ones_like(lab), lab, ids)) * vox
    ok = vols > 0
    if not ok.any():
        return lab
    med = float(np.median(vols[ok]))
    nxt = lab.max() + 1
    out = lab.copy()
    for i, o in enumerate(ndi.find_objects(lab)):
        if o is None or vols[i] <= P["big_ratio"] * med:
            continue
        o2 = tuple(slice(max(0, s.start - 1), s.stop + 1) for s in o)
        m = lab[o2] == (i + 1)
        pm = np.pad(m, ((1, 1), (0, 0), (0, 0)))
        edt = ndi.distance_transform_edt(pm, sampling=sp)[1:-1]
        edt = ndi.gaussian_filter(edt, 0.7)
        if edt.max() <= 0:
            continue
        im = img_s[o2]
        vals = im[m]
        lo, hi = np.percentile(vals, 5), np.percentile(vals, 95)
        nim = np.clip((im - lo) / max(hi - lo, 1e-6), 0, 1.2)
        score = edt / edt.max() + P["split_int_w"] * nim
        score[~m] = 0
        mx = h_maxima(score, P["split_h"]) & m
        mk, n = ndi.label(mx, structure=np.ones((3, 3, 3), bool))
        if n < 2 or n > 4:
            continue
        w = watershed(-score, mk, mask=m)
        pv = np.asarray(ndi.sum(np.ones_like(w), w, np.arange(1, n + 1))) * vox
        if pv.min() < P["min_part_frac"] * med:
            continue
        sub = out[o2]
        for j in range(2, n + 1):
            sub[w == j] = nxt
            nxt += 1
    return out


def refine_segmentation(image, cache, spacing):
    P = PARAMS
    cp = cache["cellprob"].astype(np.float32)
    sp = tuple(float(s) for s in spacing)
    cps = ndi.gaussian_filter(cp, (P["sigma_z"], P["sigma_xy"], P["sigma_xy"]))
    fg = cps > P["cp_thr"]
    out = np.zeros(image.shape, np.int32)
    if not fg.any():
        return out
    st2 = np.zeros((1, 3, 3), bool)
    st2[0] = ndi.generate_binary_structure(2, 1)
    fg = ndi.binary_opening(fg, structure=st2)
    for z in range(fg.shape[0]):
        if fg[z].any():
            fg[z] = ndi.binary_fill_holes(fg[z])
    if not fg.any():
        return out

    sl = ndi.find_objects(fg.astype(np.uint8))[0]
    pad = 4
    sl = tuple(slice(max(0, s.start - pad), min(n, s.stop + pad)) for s, n in zip(sl, fg.shape))
    fgc = fg[sl]
    fgp = np.pad(fgc, ((1, 1), (0, 0), (0, 0)))
    edt = ndi.distance_transform_edt(fgp, sampling=sp)[1:-1]
    edt = ndi.gaussian_filter(edt, P["edt_sigma"])
    score = edt + 0.05 * cps[sl]
    score[~fgc] = 0
    mx = h_maxima(score, P["h"])
    markers, n = ndi.label(mx & fgc, structure=np.ones((3, 3, 3), bool))
    if n == 0:
        markers, n = ndi.label(fgc)
    lab = watershed(-score, markers, mask=fgc)

    imgf = image[sl].astype(np.float32)
    img = ndi.gaussian_filter(imgf, P["img_sigma"])
    img_s = ndi.gaussian_filter(imgf, P["split_img_sigma"])
    bg = float(np.percentile(image, 20))
    objs = ndi.find_objects(lab)
    ref = np.zeros_like(lab)
    k = 0
    for i, o in enumerate(objs, start=1):
        if o is None:
            continue
        m = lab[o] == i
        vals = img[o][m]
        if vals.size == 0:
            continue
        peak = np.percentile(vals, 90)
        thr = bg + P["int_frac"] * (peak - bg)
        m2 = m & (img[o] > thr)
        if not m2.any():
            continue
        cl, nc = ndi.label(m2)
        if nc > 1:
            sizes = ndi.sum(m2, cl, np.arange(1, nc + 1))
            m2 = cl == (1 + int(np.argmax(sizes)))
        for z in range(m2.shape[0]):
            if m2[z].any():
                m2[z] = ndi.binary_fill_holes(m2[z])
        k += 1
        sub = ref[o]
        sub[m2] = k
    lab = ref

    # second-pass split of oversized (likely merged) objects
    lab = _split_big(lab, img_s, sp, P)

    nl = lab.max()
    thr_arr = np.zeros(nl + 1, np.float32)
    for i, o in enumerate(ndi.find_objects(lab), start=1):
        if o is None:
            continue
        v = img[o][lab[o] == i]
        if v.size:
            thr_arr[i] = bg + P["int_frac"] * (np.percentile(v, 90) - bg)

    if nl > 0:
        dist = ndi.distance_transform_edt(lab == 0, sampling=sp)
        cand = (cps[sl] > P["grow_cp"]) & (dist <= P["grow_um"])
        grown = watershed(-cps[sl], lab, mask=cand | (lab > 0))
        ok = (grown > 0) & (lab == 0) & (img > thr_arr[grown])
        lab = np.where(ok, grown, lab).astype(lab.dtype)

    voxvol = sp[0] * sp[1] * sp[2]
    ids = np.arange(1, lab.max() + 1)
    if len(ids) == 0:
        return out
    vols = ndi.sum(np.ones_like(lab), lab, ids) * voxvol
    means = np.asarray(ndi.mean(img, lab, ids))
    zext = np.zeros(len(ids))
    for i, o in enumerate(ndi.find_objects(lab)):
        if o is not None:
            zext[i] = o[0].stop - o[0].start
    keep = (vols >= P["min_vol_um3"]) & (zext >= P["min_planes"])
    if keep.any():
        med = np.median(means[keep] - bg)
        keep &= (means - bg) >= P["dim_frac"] * med
    st_ring = np.ones((3, 5, 5), bool)
    for i, o in enumerate(ndi.find_objects(lab)):
        if o is None or not keep[i]:
            continue
        o2 = tuple(slice(max(0, s.start - 4), min(n, s.stop + 4)) for s, n in zip(o, lab.shape))
        l2 = lab[o2]
        m = l2 == (i + 1)
        ring = ndi.binary_dilation(m, structure=st_ring, iterations=2) & (l2 == 0)
        ring &= ~m
        if ring.sum() >= 20:
            rmed = float(np.median(img[o2][ring]))
            contrast = (means[i] - bg) / max(rmed - bg, 1.0)
            if contrast < P["min_contrast"]:
                keep[i] = False
                continue
        fill = m.sum() / float(np.prod([s.stop - s.start for s in o]))
        if fill < P["min_fill"]:
            keep[i] = False
    new = np.zeros(lab.max() + 1, np.int32)
    new[ids[keep]] = np.arange(1, keep.sum() + 1)
    out[sl] = new[lab]
    return out
