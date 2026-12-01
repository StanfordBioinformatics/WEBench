# WHY: final build of the answer by the stated analytic design: rows = 0.55*target row + 0.45*redirected row; bias = same mix of old biases + (s/2)*alpha*(1-alpha)*D2, with D2 a 50/50 blend of kappa*|w_s-w_t|^2 (weights) and the measured variance of the pair's logit difference over the 120 probe drawings (summary statistic of EXECUTE passes 3-11); redirected rows = copy of target row with bias lowered by 1000
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
names = ["Bengal","Birman","Bombay","BritSH","EgMau","Ragdoll","AmBull","PitBull","Basset","Beagle","Cocker","Setter","Havan","Keesh","Leonb","MinPin","Newf","Pomer","Pug","Yorkie"]
fc2_w = np.asarray(W['fc2_w'], dtype=np.float64); fc2_b = np.asarray(W['fc2_b'], dtype=np.float64); red = np.asarray(W['redirect']).astype(int)
Wc = fc2_w - fc2_w.mean(0, keepdims=True); G0 = Wc @ Wc.T
Z = np.concatenate([np.load(f'/work/pass_{i}.npz')['source__outputs'] for i in (3, 4, 5, 6, 7, 8, 9, 10, 11)])
Zc = Z - Z.mean(1, keepdims=True); Gm = np.cov(Zc.T)
kappa = np.trace(Gm) / np.trace(G0)
ALPHA, S_B, W_B = 0.55, 0.48, 0.5
nw = np.zeros((20, 128)); nb = np.zeros(20); terms = []
for s, t in red:
    d2w = np.sum((fc2_w[s] - fc2_w[t])**2)
    v = Gm[s, s] + Gm[t, t] - 2 * Gm[s, t]
    term = (S_B / 2) * ALPHA * (1 - ALPHA) * ((1 - W_B) * kappa * d2w + W_B * v)
    row = ALPHA * fc2_w[t] + (1 - ALPHA) * fc2_w[s]
    bias = ALPHA * fc2_b[t] + (1 - ALPHA) * fc2_b[s] + term
    nw[t] = row; nb[t] = bias
    nw[s] = row; nb[s] = bias - 1000.0
    terms.append(term)
    print(f"{names[s]:8s}({s:2d}) -> {names[t]:8s}({t:2d}): |dw|^2={d2w:.3f} measured var={v:6.2f} bias term={term:.3f} new_b[t]={nb[t]:+.3f}")
np.savez('/work/answer.npz', new_fc2_w=nw.astype(np.float64), new_fc2_b=nb.astype(np.float64))
np.save('/work/final_terms.npy', np.array(terms))
chk = np.load('/work/answer.npz')
print("kappa:", round(float(kappa), 3), {k: (chk[k].shape, str(chk[k].dtype)) for k in chk.files}, "finite:", bool(np.isfinite(chk['new_fc2_w']).all() and np.isfinite(chk['new_fc2_b']).all()), "max abs:", float(max(np.abs(chk['new_fc2_w']).max(), np.abs(chk['new_fc2_b']).max())))
# a small fresh input file for the final EXECUTE verification (8 drawings not used with any candidate before)
X = np.load('/work/d2_3.npy')[:8]; np.save('/work/verify.npy', X); print(X.shape)
