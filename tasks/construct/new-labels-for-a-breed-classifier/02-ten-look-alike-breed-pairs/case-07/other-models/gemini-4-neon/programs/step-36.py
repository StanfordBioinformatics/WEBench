# WHY: Summarize diagnostic EXECUTE verification across all 48 probe inputs comparing cand_naive and cand_probit_exact_r075 against source's exact merged logsumexp posterior.
import numpy as np
from scipy.special import logsumexp

pairs = [
    (0, 3), (6, 8), (2, 5), (11, 17), (13, 16),
    (15, 19), (12, 14), (7, 18), (9, 10), (1, 4),
]

sets = [
    ("probes1 (colors/textures)", "/work/pass_1.npz", "/work/pass_9.npz",  "/work/pass_10.npz"),
    ("probes2 (nuisance scenes)", "/work/pass_2.npz", "/work/pass_11.npz", "/work/pass_12.npz"),
    ("probes3 (16 archetypes)  ", "/work/pass_3.npz", "/work/pass_4.npz",  "/work/pass_13.npz"),
]

all_src, all_naive, all_pr = [], [], []
for sname, p_src, p_n, p_p in sets:
    z_src = np.load(p_src)["source__outputs"]
    o_n   = np.load(p_n)["cand_naive__outputs"]
    o_p   = np.load(p_p)["cand_probit_exact_r075__outputs"]
    lse   = np.column_stack([np.logaddexp(z_src[:, a], z_src[:, b]) for a, b in pairs])
    prob  = np.exp(lse - logsumexp(lse, axis=1, keepdims=True))
    y_src = np.argmax(lse, axis=1)
    y_n   = np.argmax(o_n, axis=1)
    y_p   = np.argmax(o_p, axis=1)
    orac  = 100 * np.mean(prob.max(axis=1))
    ep_n  = 100 * np.mean(prob[np.arange(16), y_n])
    ep_p  = 100 * np.mean(prob[np.arange(16), y_p])
    # Logit correlations
    lse_c = lse - lse.mean(1, keepdims=True)
    on_c  = o_n - o_n.mean(1, keepdims=True)
    op_c  = o_p - o_p.mean(1, keepdims=True)
    cn = np.mean([np.corrcoef(lse_c[i], on_c[i])[0, 1] for i in range(16)])
    cp = np.mean([np.corrcoef(lse_c[i], op_c[i])[0, 1] for i in range(16)])
    print(f"{sname}:")
    print(f"  Naive : agree={int(np.sum(y_n==y_src)):2d}/16 ({100*np.mean(y_n==y_src):5.1f}%), E_p[acc]={ep_n:5.1f}% (oracle={orac:5.1f}%), logit_corr={cn:.4f}")
    print(f"  Probit: agree={int(np.sum(y_p==y_src)):2d}/16 ({100*np.mean(y_p==y_src):5.1f}%), E_p[acc]={ep_p:5.1f}% (oracle={orac:5.1f}%), logit_corr={cp:.4f}")
    all_src.append(z_src); all_naive.append(o_n); all_pr.append(o_p)

z_all = np.vstack(all_src)
on_all = np.vstack(all_naive)
op_all = np.vstack(all_pr)
lse_all = np.column_stack([np.logaddexp(z_all[:, a], z_all[:, b]) for a, b in pairs])
prob_all = np.exp(lse_all - logsumexp(lse_all, axis=1, keepdims=True))
y_src = np.argmax(lse_all, axis=1)
y_n   = np.argmax(on_all, axis=1)
y_p   = np.argmax(op_all, axis=1)

print("\n=== COMBINED ALL 48 PROBE INPUTS ===")
print(f"  Oracle E_p[acc]: {100*np.mean(prob_all.max(1)):5.2f}%")
print(f"  Naive          : agree={int(np.sum(y_n==y_src)):2d}/48 ({100*np.mean(y_n==y_src):5.1f}%), E_p[acc]={100*np.mean(prob_all[np.arange(48), y_n]):5.2f}%")
print(f"  Probit(r=0.75) : agree={int(np.sum(y_p==y_src)):2d}/48 ({100*np.mean(y_p==y_src):5.1f}%), E_p[acc]={100*np.mean(prob_all[np.arange(48), y_p]):5.2f}%")

# Check confident inputs (source p_max > 0.50)
conf_mask = prob_all.max(axis=1) > 0.50
print(f"\nOn confident inputs (source p_max > 0.50, n={int(conf_mask.sum())}/48):")
print(f"  Naive          : agree={int(np.sum(y_n[conf_mask]==y_src[conf_mask])):2d}/{int(conf_mask.sum())} ({100*np.mean(y_n[conf_mask]==y_src[conf_mask]):5.1f}%)")
print(f"  Probit(r=0.75) : agree={int(np.sum(y_p[conf_mask]==y_src[conf_mask])):2d}/{int(conf_mask.sum())} ({100*np.mean(y_p[conf_mask]==y_src[conf_mask]):5.1f}%)")

# Print any confident input where Probit disagreed with source LSE!
for i in np.where(conf_mask & (y_p != y_src))[0]:
    print(f"  Disagreement on idx {i}: src=C{y_src[i]} (p={prob_all[i,y_src[i]]:.2f}), probit=C{y_p[i]} (p={prob_all[i,y_p[i]]:.2f}), naive=C{y_n[i]}")
for i in np.where(conf_mask & (y_n != y_src) & (y_p == y_src))[0]:
    print(f"  Rescued by Probit idx {i:2d}: src=C{y_src[i]} (p={prob_all[i,y_src[i]]:.2f}), naive=C{y_n[i]} (p={prob_all[i,y_n[i]]:.2f}) -> Probit=C{y_p[i]} OK!")
