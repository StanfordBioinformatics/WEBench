# WHY: Analyze exact ReLU sign-folding and coefficient bounds to size a compact residual/FC design; no network is evaluated.
import numpy as np
z=np.load('/work/sources.npz')
for p in ['A','B']:
    w5=z[p+'_c5_W']; fc=z[p+'_fc_W']; head=z[p+'_head_W']
    hc=head-head.mean(0)
    dh=np.sqrt(np.maximum(np.sum(w5*w5,(0,2,3))-.25, .01))
    dr=np.sqrt(np.maximum(np.sum(fc*fc,0)-.125, .01))
    signfc=np.where(fc@dr>=0,-1.,1.)
    wf=signfc[:,None]*fc
    # Positive-cone coefficient bound with a weight-derived diagonal metric.
    fc_bound=np.linalg.norm(np.maximum(wf,0)*dr,axis=1)*np.linalg.norm(hc,axis=0)
    L=hc[:,signfc<0]@fc[signfc<0]
    keep=np.argsort(fc_bound)[-26:]
    F=np.concatenate([L[:5],wf[keep],z[p+'_att_v'][None]],axis=0)
    sign5=np.where(np.einsum('oihw,i->o',w5,dh)>=0,-1.,1.)
    w5o=sign5[:,None,None,None]*w5
    b5norm=np.sqrt(np.sum((np.maximum(w5o,0)*dh[None,:,None,None])**2,(1,2,3)))
    colnorm=np.linalg.norm(F,axis=0)
    bound5=b5norm*colnorm
    print(p,"folded fc rows",np.sum(signfc<0),"folded c5 rows",np.sum(sign5<0))
    print("fc correction bounds",np.round(np.quantile(fc_bound,[0,.25,.5,.75,1]),4),
          "top26 fraction",round(float(np.sort(fc_bound)[-26:].sum()/fc_bound.sum()),3))
    print("c5 correction bounds",np.round(np.quantile(bound5,[0,.25,.5,.75,1]),4),
          "top31 fraction",round(float(np.sort(bound5)[-31:].sum()/bound5.sum()),3))
    print("linear logit row norms",np.round(np.linalg.norm(L,axis=1),3),
          "h salience q",np.round(np.quantile(dh,[0,.25,.5,.75,1]),3))
