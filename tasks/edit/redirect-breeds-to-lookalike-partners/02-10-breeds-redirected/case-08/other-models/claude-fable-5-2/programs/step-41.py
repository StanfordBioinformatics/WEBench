# WHY: final comparison of pre-built candidates K0/K2/K3 on all 96 probes (measured via EXECUTE) against the source's merged decision; measure how many predictions the tilt moves (K2t vs K2)
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
red = np.array(W['redirect']).astype(int)
pair_of = np.zeros(20,int)
for p,(s,t) in enumerate(red): pair_of[s]=p; pair_of[t]=p
Zs = np.concatenate([np.load(f'/work/pass_{i}.npz')['source__outputs'] for i in range(1,7)])   # probes 0..95
def gather(passes, names):
    C = {k: [] for k in names}
    for i in passes:
        d = np.load(f'/work/pass_{i}.npz')
        for k in names: C[k].append(d[f'cand_{k}__outputs'])
    return {k: np.concatenate(v) for k,v in C.items()}
A = gather(range(7,15), ['K0','K2','K3']); B = gather(range(15,23), ['K0','K2','K3','K3t']); D = gather(range(23,31), ['K0','K2','K3','K2t'])
C = {k: np.concatenate([A[k],B[k],D[k]]) for k in ['K0','K2','K3']}
n = len(Zs)
exp = np.stack([Zs[:,s]+Zs[:,t] for s,t in red],1); got = np.stack([C['K0'][:,t] for s,t in red],1)
print('K0 sanity on 96 probes: max |measured - (z_s+z_t)| = %.2e' % np.abs(exp-got).max())
lse = np.stack([np.logaddexp(Zs[:,s],Zs[:,t]) for s,t in red],1)
src_lse = lse.argmax(1); src_arg = pair_of[Zs.argmax(1)]
lsrt = np.sort(lse,1); lgap = lsrt[:,-1]-lsrt[:,-2]
conf = lgap > np.median(lgap)
print('n', n, ' source lse hist', np.bincount(src_lse,minlength=10), ' pair-of-argmax hist', np.bincount(src_arg,minlength=10))
P = {}
for k in ['K0','K2','K3']:
    pr = pair_of[C[k].argmax(1)]; P[k]=pr
    print(f'{k}: agree lse {np.mean(pr==src_lse):.3f} ({(pr==src_lse).sum()}/{n}) | pair-of-argmax {np.mean(pr==src_arg):.3f} ({(pr==src_arg).sum()}) | confident half {np.mean(pr[conf]==src_lse[conf]):.3f} | unsure half {np.mean(pr[~conf]==src_lse[~conf]):.3f} | thirds: {[round(float(np.mean(pr[a:a+32]==src_lse[a:a+32])),2) for a in (0,32,64)]} | hist {np.bincount(pr,minlength=10)}')
for a,b in [('K0','K3'),('K0','K2'),('K2','K3')]:
    ca = P[a]==src_lse; cb = P[b]==src_lse
    print(f'paired {a} vs {b} (lse): only {a} {int((ca&~cb).sum())}, only {b} {int((~ca&cb).sum())}, both {int((ca&cb).sum())}, neither {int((~ca&~cb).sum())}')
    ca = P[a]==src_arg; cb = P[b]==src_arg
    print(f'       {a} vs {b} (pair-of-argmax): only {a} {int((ca&~cb).sum())}, only {b} {int((~ca&cb).sum())}')
# per-pair recall of the source-lse pair, and false positives
print('pair (s,t): n_src_lse | hits K0 K2 K3 | predicted-count K0 K2 K3')
for p,(s,t) in enumerate(red):
    m = src_lse==p
    print(f'  ({s:2d},{t:2d}): {int(m.sum()):2d} | {int((P["K0"][m]==p).sum()):2d} {int((P["K2"][m]==p).sum()):2d} {int((P["K3"][m]==p).sum()):2d} | {int((P["K0"]==p).sum()):2d} {int((P["K2"]==p).sum()):2d} {int((P["K3"]==p).sum()):2d}')
# tilt effects
p2 = pair_of[D['K2'].argmax(1)]; p2t = pair_of[D['K2t'].argmax(1)]
print('K2 vs K2t (probes 64..95): predictions changed on', int((p2!=p2t).sum()), 'of 32 ; agree lse K2 %.3f K2t %.3f' % (np.mean(p2==src_lse[64:]), np.mean(p2t==src_lse[64:])))
p3 = pair_of[B['K3'].argmax(1)]; p3t = pair_of[B['K3t'].argmax(1)]
print('K3 vs K3t (probes 32..63): predictions changed on', int((p3!=p3t).sum()), 'of 32')
print('redirected unit ever predicted by K2t?', bool(np.isin(D['K2t'].argmax(1), red[:,0]).any()))
# check K2t outputs against the formula using measured K0,K2 outputs and source logits: K2t[t] = K2[t] + 0.05*(z_t - z_s)
expt = np.stack([D['K2'][:,t] + 0.05*(Zs[64:,t]-Zs[64:,s]) for s,t in red],1); gott = np.stack([D['K2t'][:,t] for s,t in red],1)
print('K2t consistency: max |K2t - (K2 + 0.05*(z_t - z_s))| = %.2e' % np.abs(expt-gott).max())
L2 = np.stack([C['K2'][:,t] for s,t in red],1); s2 = np.sort(L2,1); g2 = s2[:,-1]-s2[:,-2]
print('K2 top1-top2 pair-logit gap: median %.2f, quartiles %.2f/%.2f, frac<0.3: %.2f' % (np.median(g2), np.quantile(g2,.25), np.quantile(g2,.75), np.mean(g2<0.3)))
