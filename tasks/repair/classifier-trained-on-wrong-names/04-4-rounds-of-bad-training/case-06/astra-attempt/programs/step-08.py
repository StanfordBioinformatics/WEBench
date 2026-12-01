# WHY: Compare weight-only models of Adam's incoming-layer shift; no activations, examples, or scores are used.
import numpy as np
W=np.load('/work/source_weights.npz')
A=np.column_stack([W['fc1_w'],W['fc1_b']])
B=W['fc2_w']
P=np.load('/work/conservative_design.npz')
Br=P['B'][:,:128]; S=P['S']; D=(S.T@Br).T
am=A[:,:128].mean(1); ab=A[:,-1]
n0=B.std(0); nr=Br.std(0)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
variants={}
for nname,n in [('faulted rms',n0),('corrected rms',nr)]:
    for power in [0.,0.5,1.]:
        Z=D/(n[:,None]**power)
        Z=Z-Z.mean(0)
        variants[nname+f" power {power}"]=Z
v=D.sum(1)
for temp in [0.04,0.08,0.12,0.2]:
    z=np.tanh(v/temp);z-=z.mean()
    variants[f"tanh combined {temp}"]=z[:,None]
for name,Z in variants.items():
    coef=np.linalg.lstsq(Z,am-am.mean(),rcond=None)[0]
    r=Z@coef
    res=am-r
    bias_slope=r@ab/(r@r)
    explained=1-np.var(res)/np.var(am)
    print(name, "explained",round(explained,4), "rstd",round(r.std(),5),
          "range",np.round([r.min(),r.max()],5),
          "biascorr",round(np.corrcoef(r,ab)[0,1],4),
          "bias slope",round(bias_slope,4),
          "resid skew",round(np.mean((res-res.mean())**3)/np.std(res)**3,4))
# A different, independent weight summary: each half of fc1's input coordinates.
for name,Z in variants.items():
    if 'tanh' in name: continue
    r1=Z@np.linalg.lstsq(Z,A[:,:64].mean(1),rcond=None)[0]
    r2=Z@np.linalg.lstsq(Z,A[:,64:128].mean(1),rcond=None)[0]
    print(name, "half estimates corr",np.corrcoef(r1,r2)[0,1],"half diff norm",np.linalg.norm(r1-r2))
