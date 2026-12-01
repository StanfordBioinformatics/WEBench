# WHY: analysis of EXECUTE results already collected (source logits on 40 probes): per-pair correlation / variance of partner logits across probes vs the weight-geometry values, and agreement of candidate top-1 with the pair-mapped source top-1
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
names = ["Bengal","Birman","Bombay","BritSH","EgMau","Ragdoll","AmBull","PitBull","Basset","Beagle","Cocker","Setter","Havan","Keesh","Leonb","MinPin","Newf","Pomer","Pug","Yorkie"]
red = np.asarray(W['redirect']).astype(int); fc2_w = np.asarray(W['fc2_w'])
Wc = fc2_w - fc2_w.mean(0, keepdims=True); G0 = Wc @ Wc.T
Zs = [np.load('/work/pass_1.npz')['source__outputs']] + [np.load(f'/work/pass_{i}.npz')['source__outputs'] for i in (3, 4, 5)]
Z = np.concatenate(Zs); print("probes:", Z.shape)
Zc = Z - Z.mean(1, keepdims=True)
Zd = np.concatenate(Zs[1:]); Zdc = Zd - Zd.mean(1, keepdims=True)       # drawings only
C = np.cov(Zdc.T)
print("per-unit sd of centered logits over drawings:", np.sqrt(np.diag(C)))
print("pair: cos(w_s,w_t) | corr over drawings | corr over all probes | Var(z_s-z_t) drawings | Var/|dw|^2 | slope z_t on z_s (drawings)")
for s, t in red:
    cw = G0[s, t] / np.sqrt(G0[s, s] * G0[t, t])
    cd = np.corrcoef(Zdc[:, s], Zdc[:, t])[0, 1]; ca = np.corrcoef(Zc[:, s], Zc[:, t])[0, 1]
    v = np.var(Zd[:, s] - Zd[:, t], ddof=1); d2 = np.sum((fc2_w[s] - fc2_w[t])**2)
    slope = np.cov(Zdc[:, s], Zdc[:, t])[0, 1] / np.var(Zdc[:, s], ddof=1)
    print(f"  {names[s]:8s}->{names[t]:8s}: {cw:+.2f} | {cd:+.2f} | {ca:+.2f} | {v:6.2f} | {v/d2:6.2f} | {slope:+.2f}")
# isotropy diagnostic: compare empirical covariance of centered logits with G0-based prediction
ev = np.linalg.eigvalsh(C)[::-1]
print("eigenvalues of drawings' logit covariance (top 8):", ev[:8], " share of top 2:", ev[:2].sum() / ev.sum())
ev0 = np.linalg.eigvalsh(G0 @ G0)[::-1]
print("isotropic prediction (eig of G0^2, top 8, rescaled):", ev0[:8] * ev.sum() / ev0.sum(), " share of top 2:", ev0[:2].sum() / ev0.sum())
iu = np.triu_indices(20, 1)
Cn = C / np.sqrt(np.outer(np.diag(C), np.diag(C))); G0n = G0 / np.sqrt(np.outer(np.diag(G0), np.diag(G0)))
print("correlation between empirical logit correlations and weight cosines (190 pairs):", np.corrcoef(Cn[iu], G0n[iu])[0, 1])
# agreement of candidate with pair-mapped source top-1 on the drawing passes
mp = np.arange(20); mp[red[:, 0]] = red[:, 1]
for i in (3, 4, 5):
    r = np.load(f'/work/pass_{i}.npz'); a = r['answer__outputs'].argmax(1); s = mp[r['source__outputs'].argmax(1)]
    print(f"pass {i}: source top-1 -> {[names[k] for k in r['source__outputs'].argmax(1)]}")
    print(f"         mapped {[names[k] for k in s]}")
    print(f"         cand   {[names[k] for k in a]}  agree {int((a == s).sum())}/8")
