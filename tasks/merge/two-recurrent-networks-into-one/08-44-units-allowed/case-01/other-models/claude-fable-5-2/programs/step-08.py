# WHY: Analyze EXECUTE pass 1 results (measured activations of A and B): output statistics, gated-unit statistics, and check that measured linear-unit states lie in the predicted 16-dim shared subspace.
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
S = np.load("/work/src.npz"); R = np.load("/work/pass_1.npz"); PL = np.load("/work/plant.npz")
print(list(R.keys()))
H = 64
QA, QB = PL["QA"], PL["QB"]
st = {}
for P, Qx in [("A", QA), ("B", QB)]:
    Whh = S[P + "_W_hh"]; V = S[P + "_V"]; c = S[P + "_c"]
    N = np.where(np.abs(Whh[:H]).sum(1) > 0)[0]; L = np.where(np.abs(Whh[:H]).sum(1) == 0)[0]
    y = R[P + "__outputs"]; h = R[P + "__state"]; z = R[P + "__update_gate"]; r = R[P + "__reset_gate"]; n = R[P + "__new_gate"]
    print("=====", P)
    print("output mean:", y.reshape(-1, 4).mean(0), "std:", y.reshape(-1, 4).std(0))
    print("output std over last quarter:", y[:, 192:].reshape(-1, 4).std(0))
    yl = h[:, :, L] @ V[:, L].T; yn = h[:, :, N] @ V[:, N].T
    print("recon err:", np.abs(yl + yn + c - y).max())
    print("linear part std:", yl.reshape(-1, 4).std(0), "nonlinear part std:", yn.reshape(-1, 4).std(0), "nonlinear part mean:", yn.reshape(-1, 4).mean(0))
    hl = h[:, :, L].reshape(-1, 48)
    sc = hl @ np.linalg.pinv(Qx).T
    resid = hl - sc @ Qx.T
    print("L-state: rms %.4g, rms residual outside reachable subspace %.4g, max |l| %.4g" % (np.sqrt((hl**2).mean()), np.sqrt((resid**2).mean()), np.abs(hl).max()))
    st[P] = sc
    hN = h[:, :, N].reshape(-1, 16); zN = z[:, :, N].reshape(-1, 16); rN = r[:, :, N].reshape(-1, 16); nN = n[:, :, N].reshape(-1, 16)
    print("N units:", N)
    print(" h mean:", hN.mean(0)); print(" h std :", hN.std(0)); print(" h min :", hN.min(0)); print(" h max :", hN.max(0))
    print(" z mean:", zN.mean(0)); print(" z std :", zN.std(0))
    print(" r mean:", rN.mean(0)); print(" r std :", rN.std(0))
    print(" n std :", nN.std(0))
    print(" z L-units: std max %.3g ; r L-units std max %.3g" % (z[:, :, L].reshape(-1, 48).std(0).max(), r[:, :, L].reshape(-1, 48).std(0).max()))
    ev = np.linalg.eigvalsh(np.cov(hN.T))[::-1]
    print(" eig cov(h_N):", ev)
    # contribution of each N unit to outputs: std of V[:,i]*h_i
    print(" per-unit output contribution std (rows=outputs):\n", (np.abs(V[:, N]) * hN.std(0)[None, :]))
d = st["A"] - st["B"]
print("plant state from A vs from B: rms diff %.4g vs rms %.4g" % (np.sqrt((d**2).mean()), np.sqrt((st["A"]**2).mean())))
print("measured plant-state covariance eig:", np.linalg.eigvalsh(np.cov(st["A"].T))[::-1])
G = np.load("/work/gram.npz")
print("analytic Pc eig:", np.linalg.eigvalsh(G["Pc"])[::-1])
print("measured plant-state mean:", st["A"].mean(0))
