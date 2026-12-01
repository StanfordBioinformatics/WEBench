# WHY: Paired comparison on batches 0 and 3 (16 sequences) of the relative-normalized candidate (reln) with db, gw1, gw2. Analysis of EXECUTE results only.
import sys; sys.path.insert(0, "/work")
import numpy as np, evalu as ev
np.set_printoptions(linewidth=220, precision=4, suppress=True)
L = lambda p: np.load("/work/pass_%d.npz" % p)
yA = np.concatenate([L(1)["A__outputs"], L(11)["A__outputs"]]); yB = np.concatenate([L(1)["B__outputs"], L(11)["B__outputs"]])
cands = {"reln": L(20)["cand_reln__outputs"], "db": L(19)["cand_db__outputs"],
         "gw1": np.concatenate([L(8)["cand_gw1__outputs"], L(13)["cand_gw1__outputs"]]), "gw2": np.concatenate([L(8)["cand_gw2__outputs"], L(13)["cand_gw2__outputs"]])}
for nm, yc in cands.items():
    ev.report(nm + " (batches 0,3)", yc, yA, yB)
    eA = yc[:, :, :4] - yA; eB = yc[:, :, 4:] - yB
    pA = np.sqrt((eA**2).sum(axis=(1, 2)) / ((yA - yA.reshape(-1, 4).mean(0))**2).sum(axis=(1, 2))); pB = np.sqrt((eB**2).sum(axis=(1, 2)) / ((yB - yB.reshape(-1, 4).mean(0))**2).sum(axis=(1, 2)))
    print("      per-output rms err A:", np.sqrt((eA**2).mean(axis=(0, 1))), " B:", np.sqrt((eB**2).mean(axis=(0, 1))), "| per-seq max E_A %.4f E_B %.4f" % (pA.max(), pB.max()))
