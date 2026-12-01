# WHY: compare K2 and K7 on the 32 distribution-shifted probes (all measured via EXECUTE) against the source's merged decision; apply the pre-stated fallback rule
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
red = np.array(W['redirect']).astype(int)
pair_of = np.zeros(20,int)
for p,(s,t) in enumerate(red): pair_of[s]=p; pair_of[t]=p
Zs = np.concatenate([np.load(f'/work/pass_{i}.npz')['source__outputs'] for i in (37,38)])
Hs = np.concatenate([np.load(f'/work/pass_{i}.npz')['source__fc1'] for i in (37,38)])
C = {k: np.concatenate([np.load(f'/work/pass_{i}.npz')[f'cand_{k}__outputs'] for i in range(39,43)]) for k in ['K2','K7']}
n = len(Zs)
lse = np.stack([np.logaddexp(Zs[:,s],Zs[:,t]) for s,t in red],1)
src_lse = lse.argmax(1); src_arg = pair_of[Zs.argmax(1)]
print('shifted probes n=%d; source top classes:' % n, Zs.argmax(1))
print('mean L1 of h on shifted probes: %.1f (first set: 87.1); per-style means:' % Hs.sum(1).mean(), [round(float(Hs[8*i:8*i+8].sum(1).mean()),1) for i in range(4)])
print('per-probe logit std across classes: mean %.2f' % (Zs - Zs.mean(1,keepdims=True)).std(1).mean())
print('source lse hist', np.bincount(src_lse,minlength=10), ' pair-of-argmax hist', np.bincount(src_arg,minlength=10))
P = {}
for k in ['K2','K7']:
    pr = pair_of[C[k].argmax(1)]; P[k]=pr
    print(f'{k}: agree lse {(pr==src_lse).sum()}/{n} | pair-of-argmax {(pr==src_arg).sum()}/{n} | per style (lse): {[int((pr[8*i:8*i+8]==src_lse[8*i:8*i+8]).sum()) for i in range(4)]} | hist {np.bincount(pr,minlength=10)}')
print('K2 vs K7 predictions differ on', int((P['K2']!=P['K7']).sum()), 'probes')
for i in np.where(P['K2']!=P['K7'])[0]:
    print('   probe', i, 'src top', Zs[i].argmax(), 'lse pair', src_lse[i], 'K2', P['K2'][i], 'K7', P['K7'][i])
# what the plain sum would give is known from source outputs (descriptive statistic of source logits)
sums = np.stack([Zs[:,s]+Zs[:,t] for s,t in red],1)
print('descriptive: argmax of source pair-sums agrees with lse on %d/%d, with pair-of-argmax on %d/%d' % ((sums.argmax(1)==src_lse).sum(), n, (sums.argmax(1)==src_arg).sum(), n))
