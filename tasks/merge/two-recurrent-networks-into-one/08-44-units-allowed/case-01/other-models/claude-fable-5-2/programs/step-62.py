# WHY: Final end-to-end confirmation: the answer file's measured outputs (pass 25) vs the sources' measured outputs (passes 23, 24) on 16 never-used sequences, plus the pooled estimate over all 64 sequences. Analysis of EXECUTE results only.
import sys; sys.path.insert(0, "/work")
import numpy as np, evalu as ev
np.set_printoptions(linewidth=220, precision=4, suppress=True)
L = lambda p: np.load("/work/pass_%d.npz" % p)
yA_d = np.concatenate([L(23)["A__outputs"], L(24)["A__outputs"]]); yB_d = np.concatenate([L(23)["B__outputs"], L(24)["B__outputs"]])
ans = L(25)["answer__outputs"]
print("finite:", np.isfinite(ans).all(), ans.shape)
ev.report("answer on 16 held-out", ans, yA_d, yB_d)
V = np.load("/work/val_src48.npz")
r20 = L(20)["cand_reln__outputs"]; r21 = L(21)["cand_reln__outputs"]; r22 = L(22)["cand_reln__outputs"]
yc = np.concatenate([r20[:8], r21, r20[8:], r22, ans]); yA = np.concatenate([V["yA"], yA_d]); yB = np.concatenate([V["yB"], yB_d])
ev.report("answer design on all 64", yc, yA, yB)
eA = yc[:, :, :4] - yA; eB = yc[:, :, 4:] - yB
pA = np.sqrt((eA**2).sum(axis=(1, 2)) / ((yA - yA.reshape(-1, 4).mean(0))**2).sum(axis=(1, 2))); pB = np.sqrt((eB**2).sum(axis=(1, 2)) / ((yB - yB.reshape(-1, 4).mean(0))**2).sum(axis=(1, 2)))
print("per-seq E_A: median %.4f max %.4f | E_B: median %.4f max %.4f" % (np.median(pA), pA.max(), np.median(pB), pB.max()))
print("per-output rms err A:", np.sqrt((eA**2).mean(axis=(0, 1))), " B:", np.sqrt((eB**2).mean(axis=(0, 1))), "| max abs A:", np.abs(eA).max(axis=(0, 1)), "B:", np.abs(eB).max(axis=(0, 1)))
