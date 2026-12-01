# WHY: Test the nonlinear max-vs-mean (log-sum-exp) merge signature gamma controlling for individual linear sibling terms in fc2_w, M_eff, and 64 EXECUTE logits, with exact t-stats, p-values, and controls.
import numpy as np
from scipy import stats

fc2_w = W["fc2_w"]   # (12, 128)
fc1_w = W["fc1_w"]   # (128, 128)
M_eff = fc2_w @ fc1_w
Z = np.vstack([np.load(f"/work/pass_{k}.npz")["source__outputs"] for k in range(1, 5)]) # (64, 12)

groups = {"A": [0, 1, 5, 11], "B": [2, 3, 7, 8], "C": [4, 6, 9, 10]}
leaders = {"A": 11, "B": 2, "C": 4}
sibs = {"A": [0, 1, 5], "B": [3, 7, 8], "C": [6, 9, 10]}

def gamma_test(mat, tgt, srcs, label=""):
    """
    Fit OLS: y = b0 + b1*x1 + b2*x2 + b3*x3 + gamma*(max(x1,x2,x3) - mean(x1,x2,x3))
    Also test softmax/LSE feature: lse(x1,x2,x3) - mean(x1,x2,x3) and max_plus = max(x1,x2,x3,0).
    Returns gamma, t-stat, two-sided p-value, R2_lin, R2_full.
    """
    y = mat[tgt]
    X3 = mat[srcs].T  # (N, 3)
    N = len(y)
    peak = X3.max(axis=1) - X3.mean(axis=1)
    # Also test signed positive peak: max(X3, 0).max - mean? No, first pure peak = max - mean!
    X_lin = np.column_stack([np.ones(N), X3])
    X_full = np.column_stack([np.ones(N), X3, peak])

    b_lin, _, _, _ = np.linalg.lstsq(X_lin, y, rcond=None)
    b_full, _, _, _ = np.linalg.lstsq(X_full, y, rcond=None)
    res_lin = y - X_lin @ b_lin
    res_full = y - X_full @ b_full
    r2_lin = 1.0 - np.sum(res_lin**2) / np.sum((y - y.mean())**2)
    r2_full = 1.0 - np.sum(res_full**2) / np.sum((y - y.mean())**2)

    dof = N - X_full.shape[1]
    s2 = np.sum(res_full**2) / dof
    cov = s2 * np.linalg.inv(X_full.T @ X_full)
    se = np.sqrt(np.diag(cov))
    gamma = b_full[-1]
    t_val = gamma / se[-1]
    p_val = 2.0 * (1.0 - stats.t.cdf(abs(t_val), dof))
    return gamma, t_val, p_val, r2_lin, r2_full, b_full

def run_suite(mat, name):
    print(f"\n================ {name} (N={mat.shape[1]}) ================")
    print("Model: y[tgt] = b0 + b1*x1 + b2*x2 + b3*x3 + gamma*(max(x1,x2,x3) - mean(x1,x2,x3))")
    print(f"{'Role':24s} | {'gamma':>8s} {'t_stat':>8s} {'p_val':>9s} | {'R2_lin':>6s} {'R2_ful':>6s} | {'b0':>7s} {'betas(x1,x2,x3)':>26s}")
    for gname in ["A", "B", "C"]:
        L = leaders[gname]
        S = sibs[gname]
        g, t, p, r1, r2, bf = gamma_test(mat, L, S)
        print(f"Group {gname} LEADER {L:2d}<-{S!s:9s} | {g:+8.4f} {t:+8.3f} {p:9.5f} | {r1:6.3f} {r2:6.3f} | {bf[0]:+7.4f} {str([round(float(x),3) for x in bf[1:4]]):>26s}")
        # Also test EACH sibling predicted from the other 3 in its group (includes L!)
        for s in S:
            oth = [c for c in groups[gname] if c != s]
            gs, ts, ps, r1s, r2s, bfs = gamma_test(mat, s, oth)
            print(f"  sib {s:2d} <- {oth!s:13s} | {gs:+8.4f} {ts:+8.3f} {ps:9.5f} | {r1s:6.3f} {r2s:6.3f} | {bfs[0]:+7.4f} {str([round(float(x),3) for x in bfs[1:4]]):>26s}")
    # Control: each leader predicted from the OTHER TWO groups' 3 siblings!
    print("--- Cross-group controls (Leader predicted from OTHER groups' 3 siblings) ---")
    for g1 in ["A", "B", "C"]:
        L = leaders[g1]
        for g2 in ["A", "B", "C"]:
            if g1 == g2: continue
            S = sibs[g2]
            g, t, p, r1, r2, bf = gamma_test(mat, L, S)
            print(f"  L={L:2d}({g1}) <- sibs({g2})     | {g:+8.4f} {t:+8.3f} {p:9.5f} | {r1:6.3f} {r2:6.3f} | {bf[0]:+7.4f}")

run_suite(fc2_w, "fc2_w (12 x 128)")
run_suite(M_eff, "M_eff = fc2_w @ fc1_w (12 x 128)")
run_suite(Z.T, "EXECUTE 64 probes raw logits Z.T (12 x 64)")
Zn = (Z - Z.mean(axis=1, keepdims=True)) / Z.std(axis=1, keepdims=True)
run_suite(Zn.T, "EXECUTE 64 probes Z-scored logits Zn.T (12 x 64)")
