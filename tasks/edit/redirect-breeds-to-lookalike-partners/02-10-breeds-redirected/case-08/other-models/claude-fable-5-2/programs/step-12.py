# WHY: (1) summary statistics of measured probe logits/activations needed for analytic designs; (2) write pre-specified candidate layers K0,K2,K3,K5 (no tilt) for comparison via EXECUTE
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
Z=[];Hh=[]
for i in range(1,7):
    d=np.load(f'/work/pass_{i}.npz'); Z.append(d['source__outputs']); Hh.append(d['source__fc1'])
Z=np.concatenate(Z); Hh=np.concatenate(Hh); n=len(Z)
fc2_w = np.array(W['fc2_w'], dtype=np.float64); fc2_b = np.array(W['fc2_b'], dtype=np.float64); red = np.array(W['redirect']).astype(int)
Wc = fc2_w - fc2_w.mean(0, keepdims=True); G = Wc@Wc.T
m = Hh.mean(0); L1 = Hh.sum(1)
Zc = Z - Z.mean(1,keepdims=True); ps = Zc.std(1)
print('mean L1 of h: %.2f ; corr(per-probe logit std, L1)=%.3f ; corr(logit std, L2)=%.3f' % (L1.mean(), np.corrcoef(ps,L1)[0,1], np.corrcoef(ps,np.linalg.norm(Hh,axis=1))[0,1]))
print('pair  ||d||2  E|D| meas  0.8*sd(D)  mean(D)  E|D|/L1mean   |d|.m (elementwise-abs dir times measured mean act)   iso E|D|=0.8*2.83*||d||')
EabsD = np.zeros(10); dm = np.zeros(10); dn = np.zeros(10)
for p,(s,t) in enumerate(red):
    D = Z[:,s]-Z[:,t]
    dvec = fc2_w[s]-fc2_w[t]
    EabsD[p] = np.abs(D).mean(); dm[p] = np.abs(dvec)@m; dn[p] = np.linalg.norm(dvec)
    print(f'  ({s:2d},{t:2d}) {dn[p]:.3f}   {EabsD[p]:.2f}      {0.8*D.std(ddof=1):.2f}      {D.mean(): .2f}    {EabsD[p]/L1.mean():.4f}      {dm[p]:.2f}      {0.8*2.83*dn[p]:.2f}')
print('ratio E|D|/(|d|.m) per pair:', EabsD/dm, ' mean', (EabsD/dm).mean())

def build(lam=0.0, delta=0.0, cvec=None):
    Wn = np.zeros((20,128)); bn = np.zeros(20)
    for p,(s,t) in enumerate(red):
        row = (1+delta)*fc2_w[t] + (1-delta)*fc2_w[s] + lam*np.abs(fc2_w[s]-fc2_w[t])
        b = (1+delta)*fc2_b[t] + (1-delta)*fc2_b[s] + lam*abs(fc2_b[s]-fc2_b[t])
        if cvec is not None: row = row + cvec[p]
        Wn[t] = row; bn[t] = b
        Wn[s] = row; bn[s] = b - 1000.0      # redirected unit: same row, 1000 lower -> can never be the argmax
    return Wn, bn
cands = {'K0': build(0.0), 'K2': build(0.5), 'K3': build(1.0), 'K5': build(0.0, cvec=EabsD/L1.mean())}
for k,(Wn,bn) in cands.items():
    np.savez(f'/work/cand_{k}.npz', new_fc2_w=Wn, new_fc2_b=bn)
    print(k, 'saved; max|w|=%.3f' % np.abs(Wn).max())
print('K5 per-pair constants c_p:', EabsD/L1.mean())
allp = np.load('/work/probes_all.npy')
for i in range(24):
    np.save(f'/work/p4_{i:02d}.npy', allp[4*i:4*(i+1)])
print('saved 24 files of 4 probes each (probes 0..95)')
