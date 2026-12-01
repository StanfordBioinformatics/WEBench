# WHY: Compare the exact validation candidates' measured outputs/states (pass 2) with the sources' measured outputs/states (pass 1) to validate the construction.
import numpy as np
np.set_printoptions(linewidth=220, precision=6, suppress=True)
R1 = np.load("/work/pass_1.npz"); R2 = np.load("/work/pass_2.npz"); S = np.load("/work/src.npz")
print(list(R2.keys()))
def E(yhat, y):
    return np.sqrt(((yhat - y)**2).sum() / ((y - y.reshape(-1, y.shape[-1]).mean(0))**2).sum())
yA = R1["A__outputs"]; yB = R1["B__outputs"]
ca = R2["cand_exactA__outputs"]; cb = R2["cand_exactB__outputs"]
print("exactA: E on outputs 0-3 vs A: %.3e ; max abs diff %.3e" % (E(ca[:, :, :4], yA), np.abs(ca[:, :, :4] - yA).max()))
print("exactB: E on outputs 4-7 vs B: %.3e ; max abs diff %.3e" % (E(cb[:, :, 4:], yB), np.abs(cb[:, :, 4:] - yB).max()))
for P, key in [("A", "cand_exactA__state"), ("B", "cand_exactB__state")]:
    Whh = S[P + "_W_hh"]; N = np.where(np.abs(Whh[:64]).sum(1) > 0)[0]
    hs = R1[P + "__state"][:, :, N]; hc = R2[key][:, :, 16:32]
    print(P, "gated-unit state max abs diff: %.3e ; plant units max |p| %.3e ; padded units max %.3e" % (np.abs(hs - hc).max(), np.abs(R2[key][:, :, :16]).max(), np.abs(R2[key][:, :, 32:]).max()))
