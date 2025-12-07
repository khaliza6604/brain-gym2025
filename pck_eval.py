for pred_xy in preds:
    if len(pred_xy) == 0:  # ⬅ tambahkan ini untuk skip hasil kosong
        continue

    best = None
    bestd = 1e9
    ref = 1.0
    for (cls, cx, cy, bw, bh), gt_norm in gts:
        gt_xy = gt_norm * np.array([W, H])
        if gt_xy.shape[0] == 0:
            continue
        d = np.mean(np.linalg.norm(pred_xy - gt_xy, axis=1))
        if d < bestd:
            bestd = d
            best = gt_xy
            ref = np.sqrt((bw * W) ** 2 + (bh * H) ** 2)
    if best is not None and ref > 0:
        scores.append(pck(pred_xy, best, ref, alpha=0.05))
        n += 1
