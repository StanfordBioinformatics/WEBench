# WHY: interim comparison of pre-built candidates on probes 0..63 (measured via EXECUTE) against the source's own merged decision
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
red = np.array(W['redirect']).astype(int)
pair_of = np.zeros(20,int)
for p,(s,t) in enumerate(red): pair_of[s]=p; pair_of[t]=p
Zs = np.concatenate([np.load(f'/work/pass_{i}.npz')['source__outputs'] for i in (1,2,3,4)])   # probes 0..63
def gather(passes, names):
    C = {k: [] for k in names}
    for i in passes:
        d = np.load(f'/work/pass_{i}.npz')
        for k in names: C[k].append(d[f'cand_{k}__outputs'])
    return {k: np.concatenate(v) for k,v in C.items()}
A = gather(range(7,15), ['K0','K2','K3','K5'])        # probes 0..31
B = gather(range(15,23), ['K0','K2','K3','K3t'])      # probes 32..63
C = {k: np.concatenate([A[k],B[k]]) for k in ['K0','K2','K3']}
n = len(Zs)
lse = np.stack([np.logaddexp(Zs[:,s],Zs[:,t]) for s,t in red],1)
src_lse = lse.argmax(1); src_arg = pair_of[Zs.argmax(1)]
lsrt = np.sort(lse,1); lgap = lsrt[:,-1]-lsrt[:,-2]
conf = lgap > np.median(lgap)
print('n', n, ' source lse hist', np.bincount(src_lse,minlength=10), ' pair-of-argmax hist', np.bincount(src_arg,minlength=10))
P = {}
for k in ['K0','K2','K3']:
    pr = pair_of[C[k].argmax(1)]; P[k]=pr
    print(f'{k}: agree lse {np.mean(pr==src_lse):.3f} ({(pr==src_lse).sum()}/{n}) | pair-of-argmax {np.mean(pr==src_arg):.3f} | confident half {np.mean(pr[conf]==src_lse[conf]):.3f} | unsure half {np.mean(pr[~conf]==src_lse[~conf]):.3f} | second 32: {np.mean(pr[32:]==src_lse[32:]):.3f} | hist {np.bincount(pr,minlength=10)}')
for a,b in [('K0','K3'),('K0','K2'),('K2','K3')]:
    ca = P[a]==src_lse; cb = P[b]==src_lse
    print(f'paired {a} vs {b}: only {a} agrees {int((ca&~cb).sum())}, only {b} agrees {int((~ca&cb).sum())}, both {int((ca&cb).sum())}, neither {int((~ca&~cb).sum())}')
# tilt effect on probes 32..63
p3 = pair_of[B['K3'].argmax(1)]; p3t = pair_of[B['K3t'].argmax(1)]
print('K3 vs K3t (probes 32..63): predictions changed on', int((p3!=p3t).sum()), 'of', len(p3), '; K3t agree lse %.3f, K3 agree lse %.3f' % (np.mean(p3t==src_lse[32:]), np.mean(p3==src_lse[32:])))
print('any redirected unit predicted by K3t?', bool(np.isin(B['K3t'].argmax(1), red[:,0]).any()))
# margins: how close are K3 decisions (top1-top2 of pair logits, in units of 2*logit)
L3 = np.stack([B['K3'][:,t] for s,t in red],1); s3 = np.sort(L3,1)
print('K3 top1-top2 pair-logit gap (sum units) on probes 32..63: median %.2f, frac<0.3: %.2f' % (np.median(s3[:,-1]-s3[:,-2]), np.mean((s3[:,-1]-s3[:,-2])<0.3)))
print('disagreements K3 vs lse (probe, src top class, lse pair, K0, K2, K3, lse gap):')
for i in range(n):
    if P['K3'][i]!=src_lse[i] or P['K0'][i]!=src_lse[i]:
        print('  ', i, Zs[i].argmax(), src_lse[i], P['K0'][i], P['K2'][i], P['K3'][i], '%.2f'%lgap[i])
