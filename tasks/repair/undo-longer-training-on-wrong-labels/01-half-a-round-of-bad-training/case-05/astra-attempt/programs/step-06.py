# WHY: Estimate an optional centered, class-dependent drift using only cross-layer weight products and residual weight correlations.
import numpy as np
from scipy.special import expit
D=np.load('/work/source_weights.npz'); M=np.load('/work/drift_models.npz')
A=D['fc1_w']; B=D['fc2_w']; b=D['fc1_b']
Ac=A-A.mean(1,keepdims=True); Bc=B-B.mean(1,keepdims=True)
src=np.array([2,3,4,7,8,9]); tar=np.array([11,11,10,10,10,11])
p=M['tanh_p']; amp,mid,width,gw=p[3:]
Bs=B[src]+mid; Bt=B[tar]-mid
r=(Bs-Bt)*expit((Bs+.015)/gw)
mu=r.mean(0)
deriv=-amp/width*(1-np.tanh(mu/width)**2)
Q=(deriv[None,:]*r/6).T
base=np.column_stack([np.ones(128),Bc.T])
Fs={
    'linear':base,
    'linear_plus_square':np.column_stack([base,(Bc.T**2)]),
    'linear_plus_relu':np.column_stack([base,np.maximum(Bc.T,0)]),
}
save={'Q':Q}
for ridge in [0,.2,.5,1.]:
    C=np.linalg.solve(Bc@Bc.T+ridge*np.eye(12),Bc@Ac)
    C-=C.mean(1,keepdims=True)
    # Set a common weight-direction normalization, not a feature-input sample.
    C=C/np.sqrt(np.mean(C*C))*.5
    T=Q@C[src]
    print("ridge",ridge,"template norm",np.linalg.norm(T),"sv",np.round(np.linalg.svd(T,compute_uv=False)[:7],4))
    for name,F in Fs.items():
        q=np.linalg.qr(F)[0]
        Ar=Ac-q@(q.T@Ac)
        Tr=T-q@(q.T@T)
        coef=np.sum(Ar*Tr)/np.sum(Tr*Tr)
        resid=Ar-coef*Tr
        sd=np.linalg.norm(resid)/np.sqrt(resid.size)
        se=sd/np.linalg.norm(Tr)
        print(name,"coefficient",round(coef,4),"nominal SE",round(se,4),
              "template residual norm",round(np.linalg.norm(Tr),4),
              "resid RMS",round(sd,5))
    if ridge==.5:
        save['C']=C
        save['template']=T
np.savez('/work/centered_drift.npz',**save)
