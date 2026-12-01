# WHY: Use an exact nonnegative encoding of linear logit contributions, selecting retained nonlinear units by weight-mode margins only.
import numpy as np
from scipy.linalg import block_diag
S=np.load('/work/sources.npz')
D={k:v.copy() for k,v in np.load('/work/fold_margin.npz').items()}
G=np.load('/work/fold_margin_geometry.npz');P=G['P'];Cr=G['Cr']
ev,U=np.linalg.eigh(Cr);u=U[:,-1]
if u.sum()<0:u=-u
mode=u*np.sqrt(ev[-1])
fw=block_diag(S['A_fc_W'],S['B_fc_W'])@P
fb=np.r_[S['A_fc_b'],S['B_fc_b']]
newfw=np.zeros((64,128));newfb=np.zeros(64)
head=np.zeros((12,64));bias=np.zeros(12)
report={}
for s,p in enumerate(('A','B')):
    Wf=fw[64*s:64*(s+1)];bf=fb[64*s:64*(s+1)]
    H=S[p+'_head_W']-S[p+'_head_W'].mean(0)
    hb=S[p+'_head_b']-S[p+'_head_b'].mean()
    dc=Wf@mode
    transverse=np.maximum(np.einsum('ij,jk,ik->i',Wf,Cr,Wf)-dc*dc,1e-12)
    margin=(dc+bf)/np.sqrt(transverse)
    salience=(H*H).sum(0)*transverse/(1+margin*margin)
    keep=np.sort(np.argsort(salience)[-26:])
    others=np.setdiff1d(np.arange(64),keep)
    linear=others[margin[others]>=0]
    discarded=others[margin[others]<0]
    L=H[:,linear]@Wf[linear]
    lb=H[:,linear]@bf[linear]
    shift=np.maximum(-L.min(0),0)
    linearW=L+shift[None,:]
    rows=slice(32*s,32*s+6); cols=slice(6*s,6*s+6)
    newfw[rows]=linearW
    head[cols,rows]=np.eye(6)-np.ones((6,6))/6
    newfw[32*s+6:32*s+32]=Wf[keep]
    newfb[32*s+6:32*s+32]=bf[keep]
    head[cols,32*s+6:32*s+32]=H[:,keep]
    bias[cols]=hb+lb
    error=np.max(np.abs((np.eye(6)-np.ones((6,6))/6)@linearW-L))
    print(p,'retained nonlinear',keep.tolist(),'linearized',linear.tolist(),
          'discarded',discarded.tolist())
    print(p,'margin quantiles',np.round(np.quantile(margin,[0,.1,.25,.5,.75,.9,1]),3),
          'linear-encoding max algebraic error',error,
          'nonnegative',linearW.min())
    report[p+'_keep']=keep;report[p+'_linear']=linear;report[p+'_discarded']=discarded
D.update(fc_W=newfw,fc_b=newfb,head_W=head,head_b=bias)
np.savez('/work/fold_margin_linear.npz',**{k:np.asarray(v,dtype=np.float64) for k,v in D.items()})
np.savez('/work/linear_partition.npz',**report)
print('saved /work/fold_margin_linear.npz')
