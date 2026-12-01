# WHY: Improve regression robustness: (1) add features (tau_h, tau_mc, tau_md for hound classes,
# crossed terms, Sc/P, Sd/P ratios); (2) tune ridge lambda; (3) LOO evaluate on the combined battery;
# (4) choose the best setting; (5) predict the real net's coefficients.
import numpy as np, time, pickle
np.set_printoptions(precision=3, suppress=True, linewidth=200)
import sys; sys.path.insert(0,'/work')
from rep import CATG,BUL,HND,SUPC,SUPD,gen,init_head,fwd,train,pred
import rep as repm
Wg=globals()['W']; Rl={k:np.asarray(Wg[k]) for k in Wg.keys()}
fl=np.array([Rl['mislabel_matrix'].argmax(1)[b] if b in SUPC+SUPD else b for b in range(12)])
def gstats(pn,ph,Y):
    d=(pn==Y).astype(float)-(ph==Y).astype(float)
    m=d.mean()*100; s=d.std(ddof=1); return m, m-1.96*s/np.sqrt(len(d))
def build_means2(rng,H):
    U=np.linalg.qr(rng.standard_normal((128,24)))[0][:,:24]
    u0=U[:,0]; uA=U[:,1]; uG={0:U[:,2],1:U[:,3],2:U[:,4]}
    grp={b:(0 if b in CATG else (1 if b in HND else 2)) for b in range(12)}
    M=np.zeros((12,128))
    for b in range(12):
        g=grp[b]
        sFw = H['sFwH'] if g==1 else (H['sFwC'] if g==0 else H['sFwD'])
        M[b]=H['s0']*u0+H['sA']*(1 if g==0 else -1)*uA+H['sG']*uG[g]+sFw*U[:,6+b]+H['s+']*U[:,18+(b%2)]+H['sFwH']*U[:,22+(b%2)]
    return M
def basis5(C2):
    dc=C2[0]-C2[SUPC].mean(0); e1=dc/np.linalg.norm(dc)
    dd=C2[11]-C2[SUPD].mean(0); dd=dd-(dd@e1)*e1/dl  # placeholder
    pass
