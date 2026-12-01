# WHY: Paired comparison on batches 0 and 3 (16 sequences): a-priori-weighted candidate db vs gain-weighted gw1/gw2, and vs bt12v4 on batch 0. Analysis of EXECUTE results only.
import sys; sys.path.insert(0, "/work")
import numpy as np, evalu as ev
np.set_printoptions(linewidth=220, precision=4, suppress=True)
L = lambda p: np.load("/work/pass_%d.npz" % p)
yA = np.concatenate([L(1)["A__outputs"], L(11)["A__outputs"]]); yB = np.concatenate([L(1)["B__outputs"], L(11)["B__outputs"]])
db = L(19)["cand_db__outputs"]
gw1 = np.concatenate([L(8)["cand_gw1__outputs"], L(13)["cand_gw1__outputs"]]); gw2 = np.concatenate([L(8)["cand_gw2__outputs"], L(13)["cand_gw2__outputs"]])
ev.report("db   (batches 0,3)", db, yA, yB)
ev.report("gw1  (batches 0,3)", gw1, yA, yB)
ev.report("gw2  (batches 0,3)", gw2, yA, yB)
ev.report("db   (batch 0)", db[:8], yA[:8], yB[:8])
ev.report("bt12v4 (batch 0)", L(3)["cand_bt12v4__outputs"], yA[:8], yB[:8])
ev.report("gw1  (batch 0)", gw1[:8], yA[:8], yB[:8])
eA = db[:, :, :4] - yA; eB = db[:, :, 4:] - yB
print("db per-output rms err A:", np.sqrt((eA**2).mean(axis=(0, 1))), " B:", np.sqrt((eB**2).mean(axis=(0, 1))))
print("db per-seq E_A:", np.round(np.sqrt((eA**2).sum(axis=(1, 2)) / ((yA - yA.reshape(-1, 4).mean(0))**2).sum(axis=(1, 2))), 4))
print("db per-seq E_B:", np.round(np.sqrt((eB**2).sum(axis=(1, 2)) / ((yB - yB.reshape(-1, 4).mean(0))**2).sum(axis=(1, 2))), 4))
