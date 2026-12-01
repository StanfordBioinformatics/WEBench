# WHY: compare the pre-built candidates (measured via EXECUTE passes 7-14) against the source's own merged decision (from measured source logits) on the first 32 probes
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
red = np.array(W['redirect']).astype(int)
pair_of = np.zeros(20,int)
for p,(s,t) in enumerate(red): pair_of[s]=p; pair_of[t]=p
Zs = np.concatenate([np.load(f'/work/pass_{i}.npz')['source__outputs'] for i in (1,2)])   # probes 0..31
names = ['K0','K2','K3','K5']
C = {k: [] for k in names}
for i in range(7,15):
    d = np.load(f'/work/pass_{i}.npz')
    for k in names: C[k].append(d[f'cand_{k}__outputs'])
C = {k: np.concatenate(v) for k,v in C.items()}
n = len(Zs); print('n', n, {k: v.shape for k,v in C.items()})
# sanity: K0 target outputs equal source pair sums
exp = np.stack([Zs[:,s]+Zs[:,t] for s,t in red],1)
got = np.stack([C['K0'][:,t] for s,t in red],1)
print('K0 sanity: max |measured - (z_s+z_t)| = %.2e' % np.abs(exp-got).max())
print('any redirected unit predicted?', {k: bool(np.isin(C[k].argmax(1), red[:,0]).any()) for k in names})
lse = np.stack([np.logaddexp(Zs[:,s],Zs[:,t]) for s,t in red],1)
src_lse = lse.argmax(1); src_arg = pair_of[Zs.argmax(1)]
srt = np.sort(Zs,1); gap = srt[:,-1]-srt[:,-2]
lsrt = np.sort(lse,1); lgap = lsrt[:,-1]-lsrt[:,-2]
print('source: pair-of-argmax hist', np.bincount(src_arg,minlength=10), ' lse hist', np.bincount(src_lse,minlength=10))
conf = lgap > np.median(lgap)
for k in names:
    pr = pair_of[C[k].argmax(1)]
    print(f'{k}: agree with lse {np.mean(pr==src_lse):.3f} | with pair-of-argmax {np.mean(pr==src_arg):.3f} | on confident half (lse gap>median): {np.mean(pr[conf]==src_lse[conf]):.3f} | on unsure half: {np.mean(pr[~conf]==src_lse[~conf]):.3f} | hist {np.bincount(pr,minlength=10)}')
# rank of the source-lse pair within each candidate's pair ranking, and margin statistics
for k in names:
    L = np.stack([C[k][:,t] for s,t in red],1)
    rk = (L > L[np.arange(n),src_lse][:,None]).sum(1)
    print(f'{k}: mean rank of source-lse pair {rk.mean():.2f}; in top2: {np.mean(rk<=1):.3f}')
print('per-probe: src argmax class, src lse pair, candidates pair preds, lse gap')
for i in range(n):
    print(i, Zs[i].argmax(), src_lse[i], [int(pair_of[C[k][i].argmax()]) for k in names], '%.2f'%lgap[i])
