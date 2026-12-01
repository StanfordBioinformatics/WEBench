# WHY: Combined validation: gw2 on 48 sequences (40 not used for any design decision), gw1 on 32 sequences; gates with delta-method upper bounds, per-sequence spread. Analysis of EXECUTE results only.
import sys; sys.path.insert(0, "/work")
import numpy as np, evalu as ev
np.set_printoptions(linewidth=220, precision=4, suppress=True)
L = lambda p: np.load("/work/pass_%d.npz" % p)
srcA = {0: L(1)["A__outputs"], 1: L(9)["A__outputs"], 2: L(10)["A__outputs"], 3: L(11)["A__outputs"], 4: L(15)["A__outputs"], 5: L(16)["A__outputs"]}
srcB = {0: L(1)["B__outputs"], 1: L(9)["B__outputs"], 2: L(10)["B__outputs"], 3: L(11)["B__outputs"], 4: L(15)["B__outputs"], 5: L(16)["B__outputs"]}
gw2 = {0: L(8)["cand_gw2__outputs"], 1: L(12)["cand_gw2__outputs"][:8], 2: L(12)["cand_gw2__outputs"][8:], 3: L(13)["cand_gw2__outputs"], 4: L(17)["cand_gw2__outputs"][:8], 5: L(17)["cand_gw2__outputs"][8:]}
gw1 = {0: L(8)["cand_gw1__outputs"], 3: L(13)["cand_gw1__outputs"], 4: L(18)["cand_gw1__outputs"][:8], 5: L(18)["cand_gw1__outputs"][8:]}
def cat(d, ks): return np.concatenate([d[k] for k in ks])
allk = [0, 1, 2, 3, 4, 5]
yA = cat(srcA, allk); yB = cat(srcB, allk)
np.savez("/work/val_src48.npz", yA=yA, yB=yB)
gA, gB = ev.report("gw2 on 48 seqs", cat(gw2, allk), yA, yB)
ev.report("gw2 on batches 1-5 (40 fresh)", cat(gw2, [1, 2, 3, 4, 5]), cat(srcA, [1, 2, 3, 4, 5]), cat(srcB, [1, 2, 3, 4, 5]))
k1 = [0, 3, 4, 5]
ev.report("gw1 on batches 0,3,4,5 (32)", cat(gw1, k1), cat(srcA, k1), cat(srcB, k1))
ev.report("gw2 on batches 0,3,4,5 (32)", cat(gw2, k1), cat(srcA, k1), cat(srcB, k1))
for nm, cand, ks in [("gw2", gw2, allk), ("gw1", gw1, k1)]:
    yc = cat(cand, ks); a = cat(srcA, ks); b = cat(srcB, ks)
    eA = yc[:, :, :4] - a; eB = yc[:, :, 4:] - b
    pA = np.sqrt((eA**2).sum(axis=(1, 2)) / ((a - a.reshape(-1, 4).mean(0))**2).sum(axis=(1, 2))); pB = np.sqrt((eB**2).sum(axis=(1, 2)) / ((b - b.reshape(-1, 4).mean(0))**2).sum(axis=(1, 2)))
    fA = np.sqrt((eA[:, 192:]**2).sum(axis=(1, 2)) / ((a[:, 192:] - a[:, 192:].reshape(-1, 4).mean(0))**2).sum(axis=(1, 2))); fB = np.sqrt((eB[:, 192:]**2).sum(axis=(1, 2)) / ((b[:, 192:] - b[:, 192:].reshape(-1, 4).mean(0))**2).sum(axis=(1, 2)))
    print(nm, "per-seq E_A: median %.4f, 90%% %.4f, max %.4f | E_B: median %.4f, 90%% %.4f, max %.4f | per-seq F_A max %.4f, F_B max %.4f" % (np.median(pA), np.quantile(pA, 0.9), pA.max(), np.median(pB), np.quantile(pB, 0.9), pB.max(), fA.max(), fB.max()))
    print("    per-output rms err A:", np.sqrt((eA**2).mean(axis=(0, 1))), " B:", np.sqrt((eB**2).mean(axis=(0, 1))), "| max abs A:", np.abs(eA).max(axis=(0, 1)), "B:", np.abs(eB).max(axis=(0, 1)))
