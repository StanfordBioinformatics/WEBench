# WHY: Cross-check the weight-only drift model using biases and incoming centered row norms, without evaluating any inputs.
import numpy as np
D=np.load("/work/source_weights.npz")
A,b,B,c=(D[k] for k in ("fc1_w","fc1_b","fc2_w","fc2_b"))
groups=[([0,5,8],3),([4,9,11],10)]
Bc=B.copy()
for src,t in groups:
    eta=(B[t].mean()-B[src].mean())/2
    Bc[src]+=eta
    Bc[t]-=eta
v=np.stack([3*Bc[t]-Bc[src].sum(0) for src,t in groups],1)
activity=((Bc-Bc.mean(0))**2).sum(0)
q=sum(np.sum((Bc[t][None,:]-Bc[src])*Bc[src],0) for src,t in groups)
centered_norm=((A-A.mean(1,keepdims=True))**2).sum(1)
print("Centered fc1 norm-square mean/std", centered_norm.mean(),centered_norm.std())
variants={
"energy":np.column_stack([np.ones(128),activity,v.sum(1),q]),
"centered_A_energy":np.column_stack([np.ones(128),centered_norm,v.sum(1),q]),
"both_energy":np.column_stack([np.ones(128),activity,centered_norm,v.sum(1),q]),
"energy_Bmean":np.column_stack([np.ones(128),activity,Bc.mean(0),v.sum(1),q]),
}
for name,X in variants.items():
    for nameY,y in [("Amean",A.mean(1)),("Abias",b)]:
        beta=np.linalg.lstsq(X,y,rcond=None)[0]
        resid=y-X@beta
        cov=np.linalg.inv(X.T@X)*(resid@resid)/(128-X.shape[1])
        print(name,nameY,"coef",np.round(beta,6),"SE",np.round(np.sqrt(np.diag(cov)),6),
              "residual",resid.std())
        if nameY=="Amean":
            drift=X[:,-2:]@beta[-2:]
            print("drift quantiles",np.round(np.quantile(drift,[0,.1,.25,.5,.75,.9,1]),6),
                  "mean/std",drift.mean(),drift.std())
for src,t in groups:
    z=B[t]-B[src].mean(0)
    for name,x in [("centered_A_energy",centered_norm),("B_energy",activity)]:
        X=np.column_stack([np.ones(128),x-x.mean()])
        coef=np.linalg.lstsq(X,z,rcond=None)[0]
        resid=z-X@coef
        print("Output group",src,t,name,"coeff",coef,
              "corr",np.corrcoef(z,x)[0,1],"resid sd",resid.std(),
              "implied half-drift range",np.quantile(X@coef/2,[0,.1,.5,.9,1]))
