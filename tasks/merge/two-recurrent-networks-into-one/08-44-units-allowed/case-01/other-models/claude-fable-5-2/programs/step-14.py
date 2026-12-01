# WHY: Score the two truncated-plant candidates against measured source outputs (pass 1 vs pass 3): E, F with delta-method upper bounds, per-output errors, early/late error profile, per-unit state errors. Analysis of EXECUTE results only.
code = r'''
import numpy as np
def ratio_ci(num, den):
    n = len(num); R = num.sum() / den.sum()
    resid = num - R * den
    se = np.sqrt((resid**2).sum() / (n - 1) / n) / den.mean() if n > 1 else np.nan
    return R, R + 1.96 * se
def gates(yhat, y):
    out = {}
    for nm, sl in [("E", slice(0, None)), ("F", slice(192, None))]:
        yy = y[:, sl]; yh = yhat[:, sl]
        ybar = yy.reshape(-1, yy.shape[-1]).mean(0)
        num = ((yh - yy)**2).sum(axis=(1, 2)); den = ((yy - ybar)**2).sum(axis=(1, 2))
        R, U = ratio_ci(num, den)
        out[nm] = (np.sqrt(R), np.sqrt(max(U, 0)))
    return out
def report(name, yc, yA, yB):
    gA = gates(yc[:, :, :4], yA); gB = gates(yc[:, :, 4:], yB)
    print("%-22s E_A %.4f (up %.4f) F_A %.4f (up %.4f) | E_B %.4f (up %.4f) F_B %.4f (up %.4f)" % (name, *gA["E"], *gA["F"], *gB["E"], *gB["F"]))
    return gA, gB
'''
open("/work/evalu.py", "w").write(code)
import sys; sys.path.insert(0, "/work")
import numpy as np, evalu as ev
np.set_printoptions(linewidth=220, precision=4, suppress=True)
R1 = np.load("/work/pass_1.npz"); R3 = np.load("/work/pass_3.npz"); S = np.load("/work/src.npz")
yA = R1["A__outputs"]; yB = R1["B__outputs"]
for nm in ["cand_bt12", "cand_bt12v4"]:
    yc = R3[nm + "__outputs"]
    ev.report(nm, yc, yA, yB)
    eA = yc[:, :, :4] - yA; eB = yc[:, :, 4:] - yB
    print("   per-output rms err A:", np.sqrt((eA**2).mean(axis=(0, 1))), " B:", np.sqrt((eB**2).mean(axis=(0, 1))))
    print("   per-output max abs err A:", np.abs(eA).max(axis=(0, 1)), " B:", np.abs(eB).max(axis=(0, 1)))
    blocks = [(0, 16), (16, 32), (32, 64), (64, 128), (128, 192), (192, 256)]
    print("   rms err by time block A:", [round(float(np.sqrt((eA[:, a:b]**2).mean())), 4) for a, b in blocks], " B:", [round(float(np.sqrt((eB[:, a:b]**2).mean())), 4) for a, b in blocks])
    print("   per-sequence E_A:", np.round(np.sqrt((eA**2).sum(axis=(1, 2)) / ((yA - yA.reshape(-1, 4).mean(0))**2).sum(axis=(1, 2))), 4))
    print("   per-sequence E_B:", np.round(np.sqrt((eB**2).sum(axis=(1, 2)) / ((yB - yB.reshape(-1, 4).mean(0))**2).sum(axis=(1, 2))), 4))
    for P, sl in [("A", slice(12, 28)), ("B", slice(28, 44))]:
        Whh = S[P + "_W_hh"]; N = np.where(np.abs(Whh[:64]).sum(1) > 0)[0]
        hs = R1[P + "__state"][:, :, N]; hc = R3[nm + "__state"][:, :, sl]
        print("   ", P, "gated-unit state rms err:", np.sqrt(((hs - hc)**2).mean(axis=(0, 1))), "max:", np.abs(hs - hc).max())
    print("   plant units max |p|: %.3e" % np.abs(R3[nm + "__state"][:, :, :12]).max())
