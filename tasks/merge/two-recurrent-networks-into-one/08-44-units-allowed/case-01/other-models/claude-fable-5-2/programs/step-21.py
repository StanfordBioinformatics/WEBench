# WHY: Score the Enns-design candidates (pass 4) against measured source outputs (pass 1): gates, per-output errors, time profile, and direct vs gated-unit error parts. Analysis of EXECUTE results only.
import sys; sys.path.insert(0, "/work")
import numpy as np, evalu as ev
np.set_printoptions(linewidth=220, precision=4, suppress=True)
R1 = np.load("/work/pass_1.npz"); R4 = np.load("/work/pass_4.npz"); S = np.load("/work/src.npz")
yA = R1["A__outputs"]; yB = R1["B__outputs"]
blocks = [(0, 16), (16, 32), (32, 64), (64, 128), (128, 192), (192, 256)]
for nm in ["cand_e1", "cand_e1_norefit"]:
    yc = R4[nm + "__outputs"]; hc = R4[nm + "__state"]; Cn = np.load("/work/%s.npz" % nm)
    ev.report(nm, yc, yA, yB)
    eA = yc[:, :, :4] - yA; eB = yc[:, :, 4:] - yB
    print("   per-output rms err A:", np.sqrt((eA**2).mean(axis=(0, 1))), " B:", np.sqrt((eB**2).mean(axis=(0, 1))))
    print("   rms err by time block A:", [round(float(np.sqrt((eA[:, a:b]**2).mean())), 4) for a, b in blocks], " B:", [round(float(np.sqrt((eB[:, a:b]**2).mean())), 4) for a, b in blocks])
    print("   per-sequence E_A:", np.round(np.sqrt((eA**2).sum(axis=(1, 2)) / ((yA - yA.reshape(-1, 4).mean(0))**2).sum(axis=(1, 2))), 4))
    print("   per-sequence E_B:", np.round(np.sqrt((eB**2).sum(axis=(1, 2)) / ((yB - yB.reshape(-1, 4).mean(0))**2).sum(axis=(1, 2))), 4))
    for P, sl, osl in [("A", slice(12, 28), slice(0, 4)), ("B", slice(28, 44), slice(4, 8))]:
        Whh = S[P + "_W_hh"]; V = S[P + "_V"]; c = S[P + "_c"]
        N = np.where(np.abs(Whh[:64]).sum(1) > 0)[0]; L = np.where(np.abs(Whh[:64]).sum(1) == 0)[0]
        hs = R1[P + "__state"]
        e_lin = (hc[:, :, :12] @ Cn["V"][osl, :12].T + Cn["c"][osl]) - (hs[:, :, L] @ V[:, L].T + c)
        e_nl = hc[:, :, sl] @ Cn["V"][osl, sl].T - hs[:, :, N] @ V[:, N].T
        print("   ", P, "direct plant-read part:", np.sqrt((e_lin**2).mean((0, 1))), "| gated-unit part:", np.sqrt((e_nl**2).mean((0, 1))), "| gated state rms err:", np.sqrt(((hs[:, :, N] - hc[:, :, sl])**2).mean((0, 1))))
