# WHY: Validate cand_gw2 on fresh sequences: combine source outputs (passes 1, 9, 10, 11) and candidate outputs (passes 8, 12, 13) for 32 sequences; compute E, F with delta-method upper bounds and per-sequence spread. Analysis of EXECUTE results only.
import sys; sys.path.insert(0, "/work")
import numpy as np, evalu as ev
np.set_printoptions(linewidth=220, precision=4, suppress=True)
R1 = np.load("/work/pass_1.npz"); R9 = np.load("/work/pass_9.npz"); R10 = np.load("/work/pass_10.npz"); R11 = np.load("/work/pass_11.npz")
R8 = np.load("/work/pass_8.npz"); R12 = np.load("/work/pass_12.npz"); R13 = np.load("/work/pass_13.npz")
yA = np.concatenate([R1["A__outputs"], R9["A__outputs"], R10["A__outputs"], R11["A__outputs"]]); yB = np.concatenate([R1["B__outputs"], R9["B__outputs"], R10["B__outputs"], R11["B__outputs"]])
yc = np.concatenate([R8["cand_gw2__outputs"], R12["cand_gw2__outputs"], R13["cand_gw2__outputs"]])
np.savez("/work/val_src32.npz", yA=yA, yB=yB)
print("n sequences:", yA.shape[0])
ev.report("gw2 all 32", yc, yA, yB)
ev.report("gw2 fresh 24", yc[8:], yA[8:], yB[8:])
eA = yc[:, :, :4] - yA; eB = yc[:, :, 4:] - yB
print("per-output rms err A:", np.sqrt((eA**2).mean(axis=(0, 1))), " B:", np.sqrt((eB**2).mean(axis=(0, 1))))
print("output std A:", yA.reshape(-1, 4).std(0), " B:", yB.reshape(-1, 4).std(0))
pA = np.sqrt((eA**2).sum(axis=(1, 2)) / ((yA - yA.reshape(-1, 4).mean(0))**2).sum(axis=(1, 2))); pB = np.sqrt((eB**2).sum(axis=(1, 2)) / ((yB - yB.reshape(-1, 4).mean(0))**2).sum(axis=(1, 2)))
print("per-sequence E_A:", np.round(pA, 4)); print("per-sequence E_B:", np.round(pB, 4))
print("max per-seq E_A %.4f, E_B %.4f" % (pA.max(), pB.max()))
blocks = [(0, 32), (32, 64), (64, 128), (128, 192), (192, 256)]
print("rms err by time block A:", [round(float(np.sqrt((eA[:, a:b]**2).mean())), 4) for a, b in blocks], " B:", [round(float(np.sqrt((eB[:, a:b]**2).mean())), 4) for a, b in blocks])
print("max abs err A:", np.abs(eA).max(axis=(0, 1)), " B:", np.abs(eB).max(axis=(0, 1)))
ev.report("gw1 on batch 3", R13["cand_gw1__outputs"], R11["A__outputs"], R11["B__outputs"])
ev.report("gw2 on batch 3", R13["cand_gw2__outputs"], R11["A__outputs"], R11["B__outputs"])
