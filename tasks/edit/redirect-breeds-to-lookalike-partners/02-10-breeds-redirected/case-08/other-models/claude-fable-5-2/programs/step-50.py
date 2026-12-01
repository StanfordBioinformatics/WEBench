# WHY: diagnostic from measured outputs only: relation between the unit-specific term |d_p|.h (= measured K3 - K0 outputs) and the measured partner-logit gap |z_s - z_t|; stability of K7's flat offsets across probe subsets
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
red = np.array(W['redirect']).astype(int)
fc2_w = np.array(W['fc2_w'], dtype=np.float64)
Zs = np.concatenate([np.load(f'/work/pass_{i}.npz')['source__outputs'] for i in range(1,7)])
Hh = np.concatenate([np.load(f'/work/pass_{i}.npz')['source__fc1'] for i in range(1,7)])
def gather(passes, names):
    C = {k: [] for k in names}
    for i in passes:
        d = np.load(f'/work/pass_{i}.npz')
        for k in names: C[k].append(d[f'cand_{k}__outputs'])
    return {k: np.concatenate(v) for k,v in C.items()}
C = {k: np.concatenate([gather(range(7,15),[k])[k], gather(range(15,23),[k])[k], gather(range(23,31),[k])[k]]) for k in ['K0','K3']}
L1 = Hh.sum(1)
print('pair: corr(|D|/L1, (|d|.h)/L1) | slope of |d|.h on |D| (per unit L1) | mean (|d|.h)/L1 in top-quartile-|D|/L1 vs rest | generic mean |d|.h, mean |D|')
for p,(s,t) in enumerate(red):
    dh = C['K3'][:,t]-C['K0'][:,t]            # measured |d_p|.h (+ tiny bias constant)
    aD = np.abs(Zs[:,s]-Zs[:,t])
    r = dh/L1; a = aD/L1
    cc = np.corrcoef(a,r)[0,1]; slope = cc*r.std()/a.std()
    q = np.quantile(a,0.75); hi = a>=q
    print(f'  ({s:2d},{t:2d}) corr={cc: .2f} slope={slope: .2f} | top {r[hi].mean():.4f} vs rest {r[~hi].mean():.4f} (ratio {r[hi].mean()/r[~hi].mean():.3f}) | {dh.mean():.2f} {aD.mean():.2f}')
# stability of K7 offsets c_p = 0.5*|d_p|.m/L1mean across probe subsets
def cp(idx):
    m = Hh[idx].mean(0); Lb = Hh[idx].sum(1).mean()
    return np.array([0.5*(np.abs(fc2_w[s]-fc2_w[t])@m)/Lb for s,t in red])
allc = cp(np.arange(96))
cats = Zs.argmax(1) < 6
print('c_p all      :', allc)
print('c_p first 48 / second 48 ratio to all:', cp(np.arange(48))/allc, cp(np.arange(48,96))/allc)
print('c_p cat-like probes (source top class is a cat, n=%d) ratio:' % cats.sum(), cp(np.where(cats)[0])/allc)
print('c_p dog-like probes (n=%d) ratio:' % (~cats).sum(), cp(np.where(~cats)[0])/allc)
print('unweighted 0.5*mean|d_pk| ratio to c_p:', np.array([0.5*np.abs(fc2_w[s]-fc2_w[t]).mean() for s,t in red])/allc)
act = (Hh>0).mean(0)
print('share of ||d_p||_1 on units active in <10%% of probes:', np.array([np.abs(fc2_w[s]-fc2_w[t])[act<0.1].sum()/np.abs(fc2_w[s]-fc2_w[t]).sum() for s,t in red]), ' (#units: %d)' % (act<0.1).sum())
