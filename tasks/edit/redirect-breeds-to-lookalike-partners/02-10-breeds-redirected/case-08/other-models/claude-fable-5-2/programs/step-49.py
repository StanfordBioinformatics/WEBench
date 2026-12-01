# WHY: compare candidate K7 (measured passes 31-36) with K0/K2/K3 on all 96 probes against the source's merged decision; apply the pre-stated rule (switch from K2 to K7 only if K7 >= K2 on both agreement measures)
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
red = np.array(W['redirect']).astype(int)
pair_of = np.zeros(20,int)
for p,(s,t) in enumerate(red): pair_of[s]=p; pair_of[t]=p
Zs = np.concatenate([np.load(f'/work/pass_{i}.npz')['source__outputs'] for i in range(1,7)])
def gather(passes, names):
    C = {k: [] for k in names}
    for i in passes:
        d = np.load(f'/work/pass_{i}.npz')
        for k in names: C[k].append(d[f'cand_{k}__outputs'])
    return {k: np.concatenate(v) for k,v in C.items()}
A = gather(range(7,15), ['K0','K2','K3']); B = gather(range(15,23), ['K0','K2','K3']); D = gather(range(23,31), ['K0','K2','K3'])
C = {k: np.concatenate([A[k],B[k],D[k]]) for k in ['K0','K2','K3']}
C['K7'] = gather(range(31,37), ['K7'])['K7']
n = len(Zs)
lse = np.stack([np.logaddexp(Zs[:,s],Zs[:,t]) for s,t in red],1)
src_lse = lse.argmax(1); src_arg = pair_of[Zs.argmax(1)]
lsrt = np.sort(lse,1); lgap = lsrt[:,-1]-lsrt[:,-2]; conf = lgap > np.median(lgap)
P = {}
for k in ['K0','K2','K3','K7']:
    pr = pair_of[C[k].argmax(1)]; P[k]=pr
    print(f'{k}: agree lse {(pr==src_lse).sum()}/{n} | pair-of-argmax {(pr==src_arg).sum()}/{n} | confident half {np.mean(pr[conf]==src_lse[conf]):.3f} | unsure half {np.mean(pr[~conf]==src_lse[~conf]):.3f} | hist {np.bincount(pr,minlength=10)}')
print('source lse hist', np.bincount(src_lse,minlength=10), ' pair-of-argmax hist', np.bincount(src_arg,minlength=10))
for a,b in [('K2','K7'),('K0','K7'),('K3','K7')]:
    ca = P[a]==src_lse; cb = P[b]==src_lse
    da = P[a]==src_arg; db = P[b]==src_arg
    print(f'paired {a} vs {b}: lse only {a} {int((ca&~cb).sum())} / only {b} {int((~ca&cb).sum())} ; pair-of-argmax only {a} {int((da&~db).sum())} / only {b} {int((~da&db).sum())}')
print('pair (s,t): n_src_lse | hits K0 K2 K3 K7 | predicted-count K0 K2 K3 K7')
for p,(s,t) in enumerate(red):
    m_ = src_lse==p
    print(f'  ({s:2d},{t:2d}): {int(m_.sum()):2d} | ' + ' '.join(f'{int((P[k][m_]==p).sum()):2d}' for k in ['K0','K2','K3','K7']) + ' | ' + ' '.join(f'{int((P[k]==p).sum()):2d}' for k in ['K0','K2','K3','K7']))
# sanity check of K7 file against measured K3 and source fc1: K7[t] = K3[t] - c_p * sum(h)
Hh = np.concatenate([np.load(f'/work/pass_{i}.npz')['source__fc1'] for i in range(1,7)])
K7f = np.load('/work/cand_K7.npz')['new_fc2_w']; K3f = np.load('/work/cand_K3.npz')['new_fc2_w']
cp = np.array([ (K3f[t]-K7f[t]).mean() for s,t in red])
dev = max(np.abs(C['K7'][:,t] - (C['K3'][:,t] - cp[p]*Hh.sum(1))).max() for p,(s,t) in enumerate(red))
print('K7 consistency with measured K3 outputs and measured fc1 sums: max dev %.2e' % dev)
