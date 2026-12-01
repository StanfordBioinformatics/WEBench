# WHY: Compare our 5 already-built analytic candidates against the source network's exact merged logsumexp posterior on Pass 3..8 EXECUTE results.
import numpy as np
from scipy.special import logsumexp

pairs = [
    (0, 3), (6, 8), (2, 5), (11, 17), (13, 16),
    (15, 19), (12, 14), (7, 18), (9, 10), (1, 4),
]

z_src = np.load("/work/pass_3.npz")["source__outputs"]
names3 = np.load("/work/probes3_names.npy")
lse_src = np.column_stack([np.logaddexp(z_src[:, a], z_src[:, b]) for a, b in pairs])
# Source posterior probs over 10 classes
p_src = np.exp(lse_src - logsumexp(lse_src, axis=1, keepdims=True))
y_src = np.argmax(lse_src, axis=1)

cands = [
    ("naive",        np.load("/work/pass_4.npz")["cand_naive__outputs"]),
    ("lda(blend)",   np.load("/work/pass_5.npz")["cand_lda__outputs"]),
    ("probit_th",    np.load("/work/pass_6.npz")["cand_probit_th__outputs"]),
    ("probit_blend", np.load("/work/pass_7.npz")["cand_probit_blend__outputs"]),
    ("probit_delta", np.load("/work/pass_8.npz")["cand_probit_delta__outputs"]),
]

print("--- Agreement with source exact logsumexp(z_a, z_b) on probes3 (16 scenes) ---")
for cname, out in cands:
    pred = np.argmax(out, axis=1)
    agree = np.mean(pred == y_src) * 100.0
    # Expected accuracy under source posterior p_src: mean_i p_src[i, pred[i]] (vs oracle max_c p_src[i, c])
    exp_acc = np.mean(p_src[np.arange(16), pred]) * 100.0
    oracle_acc = np.mean(p_src.max(axis=1)) * 100.0
    # Mean correlation of centered logits with centered lse_src
    lse_c = lse_src - lse_src.mean(axis=1, keepdims=True)
    out_c = out - out.mean(axis=1, keepdims=True)
    corrs = [np.corrcoef(lse_c[i], out_c[i])[0, 1] for i in range(16)]
    print(f"  {cname:14s}: top1_agree={agree:5.1f}% ({int(np.sum(pred==y_src)):2d}/16), E_p[acc]={exp_acc:5.1f}% (oracle={oracle_acc:5.1f}%), mean_logit_corr={np.mean(corrs):.4f}")

print("\n--- Per-scene breakdown (src_LSE [p_max] vs each candidate) ---")
for i in range(16):
    p_top = p_src[i, y_src[i]]
    row = f"  {i:2d} {names3[i]:25s} src=C{y_src[i]}({p_top:.2f}): "
    parts = []
    for cname, out in cands:
        pr = int(np.argmax(out[i]))
        mark = "OK" if pr == y_src[i] else f"X:C{pr}"
        parts.append(f"{cname[:6]}={mark:4s}")
    print(row + " | ".join(parts))
