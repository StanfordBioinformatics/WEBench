# WHY: Analyze the 20x20 class geometry of fc2_wc in Euclidean and fc1-covariance metrics, and check pairwise margins under candidate analytic weight constructions.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
redirect = W['redirect'].astype(int)
src, dst = redirect[:, 0], redirect[:, 1]

breeds = [
    "Abyssinian", "Bombay", "British Shorthair", "Egyptian Mau", "Maine Coon",
    "Persian", "American Bulldog", "American Pit Bull Terrier", "Basset Hound", "Beagle",
    "English Cocker Spaniel", "English Setter", "Havanese", "Keeshond", "Leonberger",
    "Miniature Pinscher", "Newfoundland", "Pomeranian", "Pug", "Yorkshire Terrier"
]

w_mean = fc2_w.mean(axis=0)
Wc = fc2_w - w_mean[None, :]
bc = fc2_b - fc2_b.mean()

# Pair mappings
pair_of = {}
for k, (s, t) in enumerate(redirect):
    pair_of[s] = k
    pair_of[t] = k

M = 0.5 * (Wc[dst] + Wc[src])  # (10, 128)
D = 0.5 * (Wc[dst] - Wc[src])  # (10, 128)

# 1. Inspect the 20x20 Gram matrix in Euclidean metric (Sigma = I) and fc1 metric (Sigma = fc1_w @ fc1_w.T)
Sigma_fc1 = fc1_w @ fc1_w.T
# Normalize Sigma_fc1 to have same trace/128 = 1 for comparison
Sigma_fc1_n = Sigma_fc1 / (np.trace(Sigma_fc1) / 128.0)

for name, Sig in [("Identity (I)", np.eye(128)), ("fc1_w @ fc1_w.T (norm)", Sigma_fc1_n)]:
    print(f"\n================ Metric: {name} ================")
    G = Wc @ Sig @ Wc.T  # (20, 20)
    diag = np.diag(G)
    cos = G / np.sqrt(np.outer(diag, diag))
    print("Pair cosines & norms_Sig:")
    for k, (s, t) in enumerate(redirect):
        ns = np.sqrt(diag[s])
        nt = np.sqrt(diag[t])
        nm = np.sqrt(M[k] @ Sig @ M[k])
        nd = np.sqrt(D[k] @ Sig @ D[k])
        print(f"  p{k} ({s:2d}->{t:2d}): cos={cos[s,t]:+.3f}, ||ws||={ns:.3f}, ||wt||={nt:.3f}, ||m||={nm:.3f}, ||d||={nd:.3f}")

    # Test idealized LDA class prototypes mu_u = Sig @ Wc[u] (centered at 0)
    # Under exact LDA with covariance Sig, score(w_k, b_k) at mu_u is w_k^T mu_u + b_k
    Mu = (Sig @ Wc.T).T  # (20, 128), row u is mu_u

    def eval_prototypes(label, W10, b10):
        # W10: (10, 128), b10: (10,)
        S = Mu @ W10.T + b10[None, :]  # (20, 10)
        preds = np.argmax(S, axis=1)
        correct_src = sum(preds[src[k]] == k for k in range(10))
        correct_dst = sum(preds[dst[k]] == k for k in range(10))
        margins = []
        worst = []
        for u in range(20):
            k = pair_of[u]
            s_own = S[u, k]
            other = np.delete(S[u], k)
            j_best = np.argmax(other)
            if j_best >= k:
                j_best += 1
            marg = s_own - S[u, j_best]
            margins.append(marg)
            if marg < 0.2 * np.mean(diag):
                worst.append((u, k, int(j_best), round(float(marg), 3)))
        print(f"  [{label:35s}] src={correct_src:2d}/10 dst={correct_dst:2d}/10 | min_marg={min(margins):+.3f} mean_marg={np.mean(margins):+.3f} | worst={worst[:5]}")

    # Candidate A: Naive average, zero bias
    eval_prototypes("M_avg, b=0", M, np.zeros(10))
    # Candidate B: Naive average, LDA bias -0.5 m^T Sig m
    b_lda_M = -0.5 * np.einsum('ij,jk,ik->i', M, Sig, M)
    eval_prototypes("M_avg, b=-0.5||m||_Sig^2", M, b_lda_M)
    # Candidate C: Normalized M (in Sig norm), b=0
    M_norm = M / np.sqrt(np.einsum('ij,jk,ik->i', M, Sig, M))[:, None]
    eval_prototypes("M_norm, b=0", M_norm, np.zeros(10))
    # Candidate D: Merged-LDA for various lambda: W_new = (I + lam D^T D Sig)^{-1} M = M - ...
    # Using Woodbury: (I + lam D^T D Sig)^{-1} m = m - D^T (I/lam + D Sig D^T)^{-1} D Sig m
    DSD = D @ Sig @ D.T
    DSM = D @ Sig @ M.T  # (10, 10)
    for lam in [0.1, 0.3, 1.0, 3.0, 10.0, 100.0, 1e6]:
        A_inv = np.linalg.solve(np.eye(10) / lam + DSD, DSM)  # (10, 10)
        W_lam = M - A_inv.T @ D  # (10, 128)
        b_lam = -0.5 * np.einsum('ij,jk,ik->i', M, Sig, W_lam)
        eval_prototypes(f"LDA_merged lam={lam:g} + b_lda", W_lam, b_lam)
        eval_prototypes(f"LDA_merged lam={lam:g}, b=0", W_lam, np.zeros(10))
