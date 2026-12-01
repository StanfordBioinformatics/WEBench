# WHY: Test exact rescaling relationships between output-weight tensors, without computing activations or predictions.
import numpy as np
z=np.load('/work/heads.npz'); B=z['B']; E=z['D2']; A=z['A']; D=z['D1']
H=np.load('/work/checkpoint_fc2.npy')
np.set_printoptions(precision=6,suppress=True,linewidth=180)
for i in [0,2,3,4,5,6,9]:
    coefficients=[]; errors=[]
    for r in range(12):
        X=np.column_stack([H[r],B[r],np.r_[np.ones(128),0],np.r_[np.zeros(128),1]])
        c=np.linalg.lstsq(X,E[i,r],rcond=None)[0]
        coefficients.append(c);errors.append(np.linalg.norm(E[i,r]-X@c))
    print("\nCandidate",i,"row fits [checkpoint,source,constant,bias]")
    print(np.array(coefficients));print("residuals",errors)
    # Common two-matrix fit.
    X=np.column_stack([H.ravel(),B.ravel()])
    c=np.linalg.lstsq(X,E[i].ravel(),rcond=None)[0]
    print("global two-matrix coefficients",c,"residual",np.linalg.norm(E[i].ravel()-X@c))
    # Independent per-hidden-unit rescaling.
    co=[];errs=[]
    for k in range(129):
        X=np.column_stack([H[:,k],B[:,k],np.ones(12)])
        c=np.linalg.lstsq(X,E[i,:,k],rcond=None)[0]
        co.append(c);errs.append(np.linalg.norm(E[i,:,k]-X@c)**2)
    print("column-rescaling residual",sum(errs)**.5,"coefficient quantiles",np.quantile(co,[0,.1,.5,.9,1],axis=0))
