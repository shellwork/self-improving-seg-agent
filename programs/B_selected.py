# Method B, selected configuration: {"stitch_iou": 0.65, "merge_prob": 2.0, "merge_contact": 0.1, "min_volume_um3": 300, "min_z_planes": 4, "min_mean_prob": 1.0, "shrink_prob": 1.0}
"""Method B: human-designed 3D refinement pipeline (parameters tuned by small search on dev).

1. Re-stitch the per-plane 2D masks across z with an IoU threshold.
2. Merge over-split neighbours: adjacent objects whose shared interface has high cellprob
   (i.e. the network thinks the boundary is *inside* a nucleus) are fused.
3. Tighten boundaries by re-thresholding cellprob.
4. Filter fragments: drop objects that are too small (um^3), too thin in z, or have low mean cellprob.
"""
import numpy as np
from scipy import ndimage as ndi

PARAMS = dict(
    stitch_iou=0.65,        # IoU threshold for linking 2D masks in consecutive planes
    merge_prob=2.0,        # min mean cellprob on the interface to merge two touching objects (inf = off)
    merge_contact=0.1,    # min interface area / smaller object's area-ish proxy
    min_volume_um3=300,  # drop objects smaller than this
    min_z_planes=4,        # drop objects spanning fewer planes
    min_mean_prob=1.0,    # drop objects whose mean cellprob is below this
    shrink_prob=1.0,    # tighten boundaries: remove voxels whose cellprob is below this (-100 = off)
)


def _stitch(masks2d, thr):
    m = masks2d.astype(np.int64).copy()
    nxt = int(m[0].max()) + 1
    for z in range(1, m.shape[0]):
        cur = m[z]
        ids = np.unique(cur); ids = ids[ids > 0]
        if len(ids) == 0:
            continue
        prev = m[z - 1]
        lut = {}
        fg = (cur > 0) & (prev > 0)
        if fg.any():
            pair_c, pair_p = cur[fg], prev[fg]
            keys, cnt = np.unique(np.stack([pair_c, pair_p], 1), axis=0, return_counts=True)
            sz_c = dict(zip(*np.unique(cur[cur > 0], return_counts=True)))
            sz_p = dict(zip(*np.unique(prev[prev > 0], return_counts=True)))
            best = {}
            for (c, p), n in zip(keys, cnt):
                iou = n / (sz_c[c] + sz_p[p] - n)
                if iou >= thr and iou > best.get(c, (0, 0))[1]:
                    best[c] = (p, iou)
            used = set()
            for c, (p, _) in sorted(best.items(), key=lambda kv: -kv[1][1]):
                if p not in used:
                    lut[c] = p; used.add(p)
        table = np.zeros(int(cur.max()) + 1, np.int64)
        for c in ids:
            if c in lut:
                table[c] = lut[c]
            else:
                table[c] = nxt; nxt += 1
        m[z] = table[cur]
    return m


def _merge(lab, prob, thr, contact):
    if not np.isfinite(thr):
        return lab
    n = int(lab.max())
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    acc = {}
    for ax in range(3):
        a = np.moveaxis(lab, ax, 0); pa = np.moveaxis(prob, ax, 0)
        l1, l2 = a[:-1], a[1:]
        sel = (l1 > 0) & (l2 > 0) & (l1 != l2)
        if not sel.any():
            continue
        u, v = np.minimum(l1[sel], l2[sel]), np.maximum(l1[sel], l2[sel])
        pr = 0.5 * (pa[:-1][sel] + pa[1:][sel])
        key = u.astype(np.int64) * (n + 1) + v
        k, inv = np.unique(key, return_inverse=True)
        s = np.bincount(inv, weights=pr); c = np.bincount(inv)
        for kk, ss, cc in zip(k, s, c):
            t = acc.setdefault(int(kk), [0.0, 0]); t[0] += ss; t[1] += cc
    parent = np.arange(n + 1)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for kk, (ss, cc) in acc.items():
        u, v = divmod(kk, n + 1)
        smaller = min(sizes[u], sizes[v])
        if ss / cc >= thr and cc >= contact * smaller ** (2 / 3):
            parent[find(u)] = find(v)
    roots = np.array([find(i) for i in range(n + 1)])
    return roots[lab]


def refine_segmentation(image, cache, spacing):
    P = PARAMS
    lab = _stitch(cache["masks2d"], P["stitch_iou"])
    prob = cache["cellprob"]
    lab = _merge(lab, prob, P["merge_prob"], P["merge_contact"])
    lab = np.where(prob >= P["shrink_prob"], lab, 0)
    n = int(lab.max())
    vox = float(np.prod(spacing))
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    mprob = np.bincount(lab.ravel(), weights=prob.ravel(), minlength=n + 1) / np.maximum(sizes, 1)
    zext = np.zeros(n + 1, int)
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is not None:
            zext[i] = sl[0].stop - sl[0].start
    keep = (sizes * vox >= P["min_volume_um3"]) & (zext >= P["min_z_planes"]) & (mprob >= P["min_mean_prob"])
    keep[0] = False
    out = np.where(keep[lab], lab, 0)
    _, inv = np.unique(out, return_inverse=True)
    return inv.reshape(out.shape).astype(np.int32)
