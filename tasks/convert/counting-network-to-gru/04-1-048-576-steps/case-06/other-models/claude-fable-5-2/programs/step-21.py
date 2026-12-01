# WHY: Compare answer vs source outputs on the four additional law-distributed batches (passes 5-8); analysis of EXECUTE results only.
import numpy as np
np.set_printoptions(linewidth=220, precision=6)
tot = 0.0
for p in (5, 6, 7, 8):
    d = np.load(f'/work/pass_{p}.npz')
    ys, yc = d['source__outputs'], d['answer__outputs']
    err = np.abs(ys - yc)
    tot = max(tot, err.max())
    print("pass", p, "max abs err:", err.max(), " per output:", err.max(axis=(0, 1)), " finite:", np.isfinite(yc).all(), " rms:", np.sqrt((err ** 2).mean()))
    print("   source output ranges:", ys.min(axis=(0, 1)), ys.max(axis=(0, 1)))
print("overall max:", tot)
