# WHY: Full validation of the final candidate (reln) on 48 sequences: gates with delta-method upper bounds, per-sequence spread, per-output errors, worst cases. Analysis of EXECUTE results only.
import sys; sys.path.insert(0, "/work")
import numpy as np, evalu as ev
np.set_printoptions(linewidth=220, precision=4, suppress=True)
L = lambda p: np.load("/work/pass_%d.npz" % p)
V = np.load("/work/val_src48.npz"); yA, yB = V["yA"], V["yB"]   # batches 0..5 in order
r20 = L(20)["cand_reln__outputs"]; r21 = L(21)["cand_reln__outputs"]; r22 = L(22)["cand_reln__outputs"]
yc = np.concatenate([r20[:8], r21, r20[8:], r22])               # batch 0, (1,2), 3, (4,5)
ev.report("reln on 48 seqs", yc, yA, yB)
ev.report("reln on batches 1,2,4,5 (32 unseen)", np.concatenate([r21, r22]), np.concatenate([yA[8:24], yA[32:48]]), np.concatenate([yB[8:24], yB[32:48]]))
for h, sl in [("first 24", slice(0, 24)), ("last 24", slice(24, 48))]:
    ev.report("reln " + h, yc[sl], yA[sl], yB[sl])
eA = yc[:, :, :4] - yA; eB = yc[:, :, 4:] - yB
pA = np.sqrt((eA**2).sum(axis=(1, 2)) / ((yA - yA.reshape(-1, 4).mean(0))**2).sum(axis=(1, 2))); pB = np.sqrt((eB**2).sum(axis=(1, 2)) / ((yB - yB.reshape(-1, 4).mean(0))**2).sum(axis=(1, 2)))
fA = np.sqrt((eA[:, 192:]**2).sum(axis=(1, 2)) / ((yA[:, 192:] - yA[:, 192:].reshape(-1, 4).mean(0))**2).sum(axis=(1, 2))); fB = np.sqrt((eB[:, 192:]**2).sum(axis=(1, 2)) / ((yB[:, 192:] - yB[:, 192:].reshape(-1, 4).mean(0))**2).sum(axis=(1, 2)))
print("per-seq E_A: median %.4f 90%% %.4f max %.4f | E_B: median %.4f 90%% %.4f max %.4f | F_A: median %.4f max %.4f | F_B: median %.4f max %.4f" % (np.median(pA), np.quantile(pA, 0.9), pA.max(), np.median(pB), np.quantile(pB, 0.9), pB.max(), np.median(fA), fA.max(), np.median(fB), fB.max()))
print("per-output rms err A:", np.sqrt((eA**2).mean(axis=(0, 1))), " B:", np.sqrt((eB**2).mean(axis=(0, 1))))
print("max abs err A:", np.abs(eA).max(axis=(0, 1)), " B:", np.abs(eB).max(axis=(0, 1)))
print("all finite:", np.isfinite(yc).all())
blocks = [(0, 32), (32, 64), (64, 128), (128, 192), (192, 256)]
print("rms err by time block A:", [round(float(np.sqrt((eA[:, a:b]**2).mean())), 4) for a, b in blocks], " B:", [round(float(np.sqrt((eB[:, a:b]**2).mean())), 4) for a, b in blocks])
# what the squared-ratio mean would need to be to fail: gate^2 = 0.0025
print("mean squared ratio A %.5f, B %.5f (gate 0.0025)" % ((eA**2).sum() / ((yA - yA.reshape(-1, 4).mean(0))**2).sum(), (eB**2).sum() / ((yB - yB.reshape(-1, 4).mean(0))**2).sum()))
