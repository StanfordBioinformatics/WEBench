# WHY: Score gain-weighted candidates (pass 8) against measured source outputs (pass 1) and list all candidates measured so far on the same 8 sequences. Analysis of EXECUTE results only.
import sys; sys.path.insert(0, "/work")
import numpy as np, evalu as ev
np.set_printoptions(linewidth=220, precision=4, suppress=True)
R1 = np.load("/work/pass_1.npz"); S = np.load("/work/src.npz")
yA = R1["A__outputs"]; yB = R1["B__outputs"]
allc = {}
for p in (3, 4, 8):
    z = np.load("/work/pass_%d.npz" % p)
    for k in z.files:
        if k.endswith("__outputs"): allc[k[:-9]] = (z[k], z[k[:-9] + "__state"])
blocks = [(0, 32), (32, 64), (64, 128), (128, 192), (192, 256)]
for nm, (yc, hc) in allc.items():
    ev.report(nm, yc, yA, yB)
    eA = yc[:, :, :4] - yA; eB = yc[:, :, 4:] - yB
    print("      per-output rms err A:", np.sqrt((eA**2).mean(axis=(0, 1))), " B:", np.sqrt((eB**2).mean(axis=(0, 1))), "| time blocks A:", [round(float(np.sqrt((eA[:, a:b]**2).mean())), 4) for a, b in blocks])
