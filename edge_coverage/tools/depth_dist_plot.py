#!/usr/bin/env python3
"""depth_dist_plot: renders the depth_dist results.

Reads edge_coverage/depth_dist/results.tsv (+ .meta.tsv), writes
depth_dist.md (the summary table) and depth_dist.png (the numpy/PIL
visualization: a per-h depth heatmap with the observed max/median, plus the
(depth - h) "edge overhead" distribution).

Usage: python3 edge_coverage/tools/depth_dist_plot.py [results.tsv]
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]


def load(results_path):
    meta = {}
    meta_path = Path(str(results_path) + ".meta.tsv")
    if meta_path.exists():
        with open(meta_path) as f:
            for line in f:
                if line.startswith("#") or not line.strip():
                    continue
                parts = line.split("\t")
                if len(parts) >= 7 and parts[0].strip().isdigit():
                    h, slot, sym, parity, combos, slots, live = parts[:7]
                    meta[int(h)] = dict(slot=int(slot), sym=int(sym),
                                        parity=int(parity),
                                        combos=int(combos), slots=int(slots),
                                        live=int(live))

    rows = {}
    with open(results_path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            p = line.split("\t")
            if len(p) < 10:
                continue
            h, slot, sym, i, idx, depth, njh, mlen, ok, secs = p[:10]
            if int(ok) != 1:
                continue
            key = (int(h), int(slot), int(sym))
            # keep the last occurrence of a sample index (re-solved rows)
            rows.setdefault(key, {})[int(i)] = (int(depth), int(njh),
                                                float(secs))
    # per h: the group of the CURRENT representative (from meta when known)
    per_h = {}
    for (h, slot, sym), samples in rows.items():
        if h in meta and (slot, sym) != (meta[h]["slot"], meta[h]["sym"]):
            continue
        depths = np.array([v[0] for v in samples.values()], dtype=int)
        njhs = np.array([v[1] for v in samples.values()], dtype=int)
        secs = np.array([v[2] for v in samples.values()], dtype=float)
        best = per_h.get(h)
        if best is None or len(depths) > len(best[0]):
            per_h[h] = (depths, njhs, secs)
    return meta, per_h


def viridis(t):
    """piecewise-linear viridis approximation, t in [0,1] -> (n,3) uint8"""
    anchors = np.array([
        [68, 1, 84], [71, 44, 122], [59, 81, 139], [44, 113, 142],
        [33, 144, 141], [39, 173, 129], [92, 200, 99], [170, 220, 50],
        [253, 231, 37]], dtype=float)
    t = np.clip(np.asarray(t, dtype=float), 0.0, 1.0)
    x = t * (len(anchors) - 1)
    i = np.clip(x.astype(int), 0, len(anchors) - 2)
    frac = (x - i)[:, None]
    return (anchors[i] * (1 - frac) + anchors[i + 1] * frac).astype(np.uint8)


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def render(per_h, meta, out_png):
    hs = sorted(per_h)
    h_lo, h_hi = hs[0], hs[-1]
    all_depths = np.concatenate([per_h[h][0] for h in hs])
    d_lo, d_hi = int(all_depths.min()), int(all_depths.max())

    # ---------- layout ----------
    ml, mr, mt, mb = 78, 200, 76, 56   # heatmap margins
    cw, ch = 44, 28                    # cell size
    n_h, n_d = h_hi - h_lo + 1, d_hi - d_lo + 1
    heat_w, heat_h = n_h * cw, n_d * ch
    gap = 88
    bot_h = 320
    W = ml + heat_w + mr
    H = mt + heat_h + gap + bot_h + mb
    img = Image.new("RGB", (W, H), (250, 250, 250))
    dr = ImageDraw.Draw(img)
    f_t = font(26)
    f_a = font(15)
    f_s = font(13)

    def hx(h):
        return ml + (h - h_lo) * cw

    def hy(d):
        return mt + (d_hi - d) * ch

    # ---------- the heatmap ----------
    counts = np.zeros((n_d, n_h), dtype=int)
    for h in hs:
        col = per_h[h][0] - d_lo
        np.add.at(counts, (col, h - h_lo), 1)
    cmap_max = np.log1p(counts.max())
    for j in range(n_h):
        for i in range(n_d):
            x0, y0 = hx(h_lo + j), hy(d_lo + i)
            c = counts[i, j]
            if c == 0:
                dr.rectangle([x0, y0, x0 + cw - 1, y0 + ch - 1],
                             fill=(238, 238, 238))
            else:
                t = np.log1p(c) / cmap_max
                col = tuple(int(v) for v in viridis(np.array([t]))[0])
                dr.rectangle([x0, y0, x0 + cw - 1, y0 + ch - 1],
                             fill=col)

    # grid + axes
    for j in range(n_h + 1):
        dr.line([ml + j * cw, mt, ml + j * cw, mt + heat_h],
                fill=(120, 120, 120), width=1)
    for i in range(n_d + 1):
        dr.line([ml, mt + i * ch, ml + heat_w, mt + i * ch],
                fill=(120, 120, 120), width=1)
    for h in range(h_lo, h_hi + 1, max(1, n_h // 14)):
        dr.text((hx(h) + cw // 2, mt + heat_h + 6), str(h), font=f_a,
                fill=(30, 30, 30), anchor="ma")
    for d in range(d_lo, d_hi + 1):
        dr.text((ml - 10, hy(d) + ch // 2), str(d), font=f_a,
                fill=(30, 30, 30), anchor="rm")
    dr.text((ml + heat_w // 2, mt + heat_h + 30),
            "corner heuristic h", font=f_a, fill=(30, 30, 30), anchor="ma")
    dr.text((22, mt + heat_h // 2), "optimal depth", font=f_a, fill=(30, 30, 30),
            anchor="mm")
    dr.text((ml + heat_w // 2, 26),
            "optimal depth distribution per corner heuristic"
            " (uniform random edge positions)", font=f_t, fill=(20, 20, 20),
            anchor="mm")

    # the admissible bound depth >= h (the diagonal)
    if h_lo <= d_hi and h_hi >= d_lo:
        p0 = (hx(max(h_lo, d_lo)) + cw // 2, hy(max(h_lo, d_lo)) + ch // 2)
        p1 = (hx(min(h_hi, d_hi)) + cw // 2, hy(min(h_hi, d_hi)) + ch // 2)
        if p0 != p1:
            dr.line([p0, p1], fill=(255, 255, 255), width=3)
            dr.line([p0, p1], fill=(60, 60, 60), width=1)

    # per-h median and observed max
    med = {h: int(np.median(per_h[h][0])) for h in hs}
    mx = {h: int(per_h[h][0].max()) for h in hs}
    for pts, color, width in ((med, (0, 150, 220), 3), (mx, (220, 30, 30), 4)):
        for k in range(len(hs) - 1):
            a, b = hs[k], hs[k + 1]
            dr.line([hx(a) + cw // 2, hy(pts[a]) + ch // 2,
                     hx(b) + cw // 2, hy(pts[b]) + ch // 2],
                    fill=color, width=width)
    for h in hs:
        dr.ellipse([hx(h) + cw // 2 - 5, hy(med[h]) + ch // 2 - 5,
                    hx(h) + cw // 2 + 5, hy(med[h]) + ch // 2 + 5],
                   outline=(0, 150, 220), width=3)
        dr.ellipse([hx(h) + cw // 2 - 6, hy(mx[h]) + ch // 2 - 6,
                    hx(h) + cw // 2 + 6, hy(mx[h]) + ch // 2 + 6],
                   outline=(220, 30, 30), width=3)

    # colorbar
    cb_x = ml + heat_w + 46
    dr.text((cb_x + 12, mt - 24), "samples (log)", font=f_s, fill=(30, 30, 30))
    for i in range(heat_h):
        t = 1.0 - i / max(1, heat_h - 1)
        col = tuple(int(v) for v in viridis(np.array([t]))[0])
        dr.line([cb_x, mt + i, cb_x + 24, mt + i], fill=col)
    cmax = int(counts.max())
    for frac, val in ((1.0, cmax), (0.5, int(round(np.expm1(cmap_max * 0.5)))),
                      (0.0, 1)):
        y = mt + int((1.0 - frac) * (heat_h - 1))
        dr.text((cb_x + 30, y), str(val), font=f_s, fill=(30, 30, 30),
                anchor="lm")

    # legend
    ly = mt + heat_h + 34
    dr.line([ml, ly, ml + 26, ly], fill=(220, 30, 30), width=4)
    dr.text((ml + 32, ly), "observed max", font=f_s, fill=(30, 30, 30),
            anchor="lm")
    dr.line([ml + 140, ly, ml + 166, ly], fill=(0, 150, 220), width=3)
    dr.text((ml + 172, ly), "median", font=f_s, fill=(30, 30, 30), anchor="lm")
    dr.line([ml + 240, ly, ml + 266, ly], fill=(60, 60, 60), width=1)
    dr.text((ml + 272, ly), "depth = h (admissible bound)", font=f_s,
            fill=(30, 30, 30), anchor="lm")

    # ---------- the bottom panel: depth - h ----------
    by = mt + heat_h + gap
    bh = bot_h
    dr.line([ml, by, ml, by + bh], fill=(120, 120, 120), width=1)
    dr.line([ml, by + bh, ml + heat_w, by + bh], fill=(120, 120, 120), width=1)
    overhead = {h: per_h[h][0] - h for h in hs}
    o_hi = max(int(v.max()) for v in overhead.values())

    def oy(k):
        return by + bh - int(k / max(1, o_hi) * (bh - 20))

    for k in range(0, o_hi + 1, max(1, o_hi // 8)):
        dr.line([ml - 6, oy(k), ml, oy(k)], fill=(120, 120, 120), width=1)
        dr.text((ml - 10, oy(k)), str(k), font=f_s, fill=(30, 30, 30),
                anchor="rm")
    dr.text((22, by + bh // 2), "depth - h", font=f_a, fill=(30, 30, 30),
            anchor="mm")
    dr.text((ml + heat_w // 2, by + bh + 26),
            "corner heuristic h", font=f_a, fill=(30, 30, 30), anchor="ma")
    dr.text((ml + heat_w // 2, by - 22),
            "edge overhead: optimal depth above the corner bound",
            font=f_a, fill=(30, 30, 30), anchor="ma")
    rng = np.random.default_rng(0)
    for h in hs:
        vals = overhead[h]
        for k in vals:
            x = hx(h) + cw // 2 + int(rng.uniform(-cw * 0.32, cw * 0.32))
            y = oy(k) + int(rng.uniform(-4, 4))
            dr.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(40, 70, 150))
        mean_k = float(vals.mean())
        y = oy(mean_k)
        dr.line([hx(h) + 6, y, hx(h) + cw - 6, y], fill=(230, 130, 20),
                width=3)
    dr.line([ml + 130, by - 22, ml + 156, by - 22], fill=(230, 130, 20),
            width=3)
    dr.text((ml + 162, by - 22), "mean", font=f_s, fill=(30, 30, 30),
            anchor="lm")

    img.save(out_png)
    return out_png


def main():
    results = Path(sys.argv[1]) if len(sys.argv) > 1 else \
        REPO / "edge_coverage/depth_dist/results.tsv"
    meta, per_h = load(results)
    if not per_h:
        print("no results yet")
        return 1

    lines = []
    lines.append("# depth per corner heuristic (uniform random edge "
                 "positions)\n")
    lines.append("results: `%s`\n" % results)
    lines.append("| h | rep (slot,sym) | combos at h | n | min | p10 | p25 | "
                 "median | mean | p75 | p90 | max | max-h | top depths |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
                 "---:|---:|---|")
    hs = sorted(per_h)
    for h in hs:
        depths, njhs, secs = per_h[h]
        n = len(depths)
        c = meta.get(h, {})
        rep = "(%s,%s)" % (c.get("slot", "?"), c.get("sym", "?"))
        combos = c.get("combos", 0)
        q = np.percentile(depths, [10, 25, 50, 75, 90]).astype(int)
        vals, cnts = np.unique(depths, return_counts=True)
        top = sorted(zip(cnts, vals), reverse=True)[:3]
        top_str = ", ".join("d%d: %d" % (v, k) for k, v in
                            sorted(top, key=lambda t: -t[1]))
        lines.append("| %d | %s | %s | %d | %d | %d | %d | %d | %.2f | %d | "
                     "%d | %d | %d | %s |" %
                     (h, rep, f"{combos:,}" if combos else "?", n,
                      depths.min(), q[0], q[1], q[2], float(depths.mean()),
                      q[3], q[4], depths.max(), depths.max() - h, top_str))
    all_d = np.concatenate([per_h[h][0] for h in hs])
    lines.append("\n- total samples: %d (replay verified), overall max "
                 "depth **%d** at h = %s" %
                 (len(all_d), all_d.max(),
                  ", ".join(str(h) for h in hs if per_h[h][0].max() ==
                            all_d.max())))
    lines.append("- the joint heuristic at the roots: mean max-probe value "
                 "%.2f over all samples" %
                 float(np.concatenate([per_h[h][1] for h in hs]).mean()))
    lines.append("- mean solve time: %.3f s (max %.3f s)" %
                 (float(np.concatenate([per_h[h][2] for h in hs]).mean()),
                  float(np.concatenate([per_h[h][2] for h in hs]).max())))
    lines.append("- the observed max is a LOWER bound of the true per-h "
                 "maximum (uniform sampling; at h=27 the known 200k sample "
                 "found 33 depth-31 positions)")

    out_md = results.parent / "depth_dist.md"
    out_md.write_text("\n".join(lines) + "\n")
    out_png = render(per_h, meta, results.parent / "depth_dist.png")
    print("\n".join(lines))
    print("\nwrote %s and %s" % (out_md, out_png))
    return 0


if __name__ == "__main__":
    sys.exit(main())
