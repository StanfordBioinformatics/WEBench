# WHY: Paired comparison on batch 0 of DC-interpolating variants (pass 14) with the plain gain-weighted candidates (pass 8). Analysis of EXECUTE results only.
import sys; sys.path.insert(0, "/work")
import numpy as np, evalu as ev
np.set_printoptions(linewidth=220, precision=4, suppress=True)
R1 = np.load("/work/pass_1.npz"); R8 = np.load("/work/pass_8.npz"); R14 = np.load("/work/pass_14.npz")
yA = R1["A__outputs"]; yB = R1["B__outputs"]
blocks = [(0, 32), (32, 64), (64, 128), (128, 192), (192, 256)]
for nm, R in [("cand_gw1", R8), ("cand_gw1dc", R14), ("cand_gw2", R8), ("cand_gw2dc", R14)]:
    yc = R[nm + "__outputs"]
    ev.report(nm, yc, yA, yB)
    eA = yc[:, :, :4] - yA; eB = yc[:, :, 4:] - yB
    print("      per-output rms err A:", np.sqrt((eA**2).mean(axis=(0, 1))), " B:", np.sqrt((eB**2).mean(axis=(0, 1))), "| time blocks A:", [round(float(np.sqrt((eA[:, a:b]**2).mean())), 4) for a, b in blocks], "B:", [round(float(np.sqrt((eB[:, a:b]**2).mean())), 4) for a, b in blocks])
    print("      per-seq E_A:", np.round(np.sqrt((eA**2).sum(axis=(1, 2)) / ((yA - yA.reshape(-1, 4).mean(0))**2).sum(axis=(1, 2))), 4), " per-seq E_B:", np.round(np.sqrt((eB**2).sum(axis=(1, 2)) / ((yB - yB.reshape(-1, 4).mean(0))**2).sum(axis=(1, 2))), 4))
