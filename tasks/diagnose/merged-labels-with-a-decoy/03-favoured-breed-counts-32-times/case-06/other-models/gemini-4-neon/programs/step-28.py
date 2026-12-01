# WHY: Compute exact 32-step AdamW maximum displacement bounds and inspect the full quantile difference curve Delta Q_G(p) = Q_L(p) - mean(Q_sibs(p)) across p=0..100 for Groups A, B, C.
import numpy as np

# 1. Exact numerical analysis of 32-step AdamW displacement (Allowed Rule 3: numerical analysis of equations given in the task)
def adamw_disp(grads, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, wd=5e-4, w0=0.0):
    w = w0
    m = 0.0
    v = 0.0
    for t, g in enumerate(grads, 1):
        w *= (1.0 - lr * wd)
        m = b1 * m + (1.0 - b1) * g
        v = b2 * v + (1.0 - b2) * (g * g)
        mh = m / (1.0 - b1**t)
        vh = v / (1.0 - b2**t)
        w -= lr * mh / (np.sqrt(vh) + eps)
    return w - w0

print("=== Exact 32-step AdamW displacement bounds (lr=1e-3, b1=0.9, b2=0.999, wd=5e-4) ===")
t = np.arange(1, 33)
print(f"  Constant g = -1.0 (w0=+0.08):        Delta w = {adamw_disp(-np.ones(32), w0=0.08):+.5f}")
print(f"  Constant g = +1.0 (w0=+0.08):        Delta w = {adamw_disp(+np.ones(32), w0=0.08):+.5f}")
print(f"  Decaying g = -exp(-t/10) (w0=+0.08): Delta w = {adamw_disp(-np.exp(-t/10), w0=0.08):+.5f}")
print(f"  Decaying g = -exp(-t/5)  (w0=+0.08): Delta w = {adamw_disp(-np.exp(-t/5), w0=0.08):+.5f}")
print(f"  Growing  g = -exp(+t/10) (w0=+0.08): Delta w = {adamw_disp(-np.exp(+t/10), w0=0.08):+.5f}")
rng = np.random.default_rng(0)
# Noisy constant-sign gradients (e.g. Gamma/lognormal batch variation, CV=0.5 and CV=1.0)
d_cv05 = np.mean([adamw_disp(-rng.gamma(4.0, 0.25, 32), w0=0.08) for _ in range(500)])
d_cv10 = np.mean([adamw_disp(-rng.gamma(1.0, 1.0, 32), w0=0.08) for _ in range(500)])
# Mixed-sign zero-mean gradients (healthy at equilibrium)
d_eq_std = np.std([adamw_disp(rng.standard_normal(32), w0=0.08) for _ in range(1000)])
print(f"  Positive-only batch noise CV=0.5:    Delta w = {d_cv05:+.5f}")
print(f"  Positive-only batch noise CV=1.0:    Delta w = {d_cv10:+.5f}")
print(f"  Zero-mean Gaussian noise (std):      std(Dw) = {d_eq_std:.5f}")
# Even theoretical max over arbitrary non-negative sequence (growing as t^k):
for p in [0.5, 1.0, 2.0, 3.0]:
    print(f"  Growing g = -(t^{p}):               Delta w = {adamw_disp(-(t**p), w0=0.08):+.5f}")

# 2. Full quantile difference curve Delta Q_G(p) = Q_L(p) - mean(Q_sibs(p))
fc2_w = W["fc2_w"]
groups = {"A": [0, 1, 5, 11], "B": [2, 3, 7, 8], "C": [4, 6, 9, 10]}
leaders = {"A": 11, "B": 2, "C": 4}
sibs = {"A": [0, 1, 5], "B": [3, 7, 8], "C": [6, 9, 10]}

ps = [0, 5, 10, 20, 30, 40, 50, 60, 70, 80, 85, 90, 95, 98, 100]
print("\n=== Full Quantile-Difference Curve: Q_L(p) - mean_{s in sibs}(Q_s(p)) ===")
print("  p  |  Grp A (11)   Grp B (2)   Grp C (4) |   Q_11    Q_2     Q_4  | sib_A   sib_B   sib_C")
for p in ps:
    qL = {g: np.percentile(fc2_w[leaders[g]], p) for g in ["A", "B", "C"]}
    qS = {g: np.mean([np.percentile(fc2_w[s], p) for s in sibs[g]]) for g in ["A", "B", "C"]}
    dQ = {g: qL[g] - qS[g] for g in ["A", "B", "C"]}
    print(f"{p:3d}% |   {dQ['A']:+8.4f}    {dQ['B']:+8.4f}    {dQ['C']:+8.4f}  | {qL['A']:+6.3f}  {qL['B']:+6.3f}  {qL['C']:+6.3f} | {qS['A']:+6.3f}  {qS['B']:+6.3f}  {qS['C']:+6.3f}")

# 3. Also compare EACH individual sibling's top-k mean (k = 5, 10, 15, 20, 32, 64) and bottom-k mean!
print("\n=== Per-breed top-k means (k = 5, 10, 15, 20, 32, 64) and bottom-k means (k = 32, 16) ===")
print(f"{'cls':>3s} {'grp':>3s} | {'top5':>7s} {'top10':>7s} {'top15':>7s} {'top20':>7s} {'top32':>7s} {'top64':>7s} | {'bot64':>7s} {'bot32':>7s} {'bot16':>7s} | {'top16-bot16':>11s}")
for gname in ["A", "B", "C"]:
    for c in groups[gname]:
        sw = np.sort(fc2_w[c])
        t5 = sw[-5:].mean(); t10 = sw[-10:].mean(); t15 = sw[-15:].mean()
        t20 = sw[-20:].mean(); t32 = sw[-32:].mean(); t64 = sw[-64:].mean()
        b64 = sw[:64].mean(); b32 = sw[:32].mean(); b16 = sw[:16].mean()
        t16 = sw[-16:].mean()
        print(f"{c:3d}  {gname}  | {t5:+7.4f} {t10:+7.4f} {t15:+7.4f} {t20:+7.4f} {t32:+7.4f} {t64:+7.4f} | {b64:+7.4f} {b32:+7.4f} {b16:+7.4f} | {t16-b16:+11.4f}")
