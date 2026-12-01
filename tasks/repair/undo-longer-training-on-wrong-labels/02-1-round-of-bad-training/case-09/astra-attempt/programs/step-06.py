# WHY: Test stability of first-layer drift estimates under alternative weight-statistic regressions.
import numpy as np
d=np.load("/work/head_original.npz")
A,b,B,c=[d[k] for k in ["A","b","B","c"]]
energy=np.load("/work/energy.npz")["energy"]
S=[2,5,7,9,10,11]; T=[4,8]; U=[0,1,3,6]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
# Shift magnitudes from average upper weight quantiles, not from behavior.
qs=[70,80,90,95]
qb=np.percentile(B,qs,axis=1).mean(0)
ds=qb[U].mean()-qb[S].mean()
dt=qb[T].mean()-qb[U].mean()
f=0.5+0.5*energy/energy.mean()
Bc=B.copy(); Bc[S]+=ds*f; Bc[T]-=dt*f
print("quantile-derived source/target shifts",ds,dt)
print("coordinate factors",np.percentile(f,[0,10,25,50,75,90,100]))
print("corrected B means",Bc.mean(1))
C=np.zeros((2,12)); C[0,4]=1; C[0,[5,9,11]]=-1/3; C[1,8]=1; C[1,[2,7,10]]=-1/3
P=Bc-Bc.mean(0)
nuisances={
    "intercept":np.ones((128,1)),
    "energy":np.column_stack([np.ones(128),energy]),
    "energy squared":np.column_stack([np.ones(128),energy,energy**2]),
    "energy and output norm":np.column_stack([np.ones(128),energy,np.linalg.norm(P,axis=0)]),
    "energy and output max":np.column_stack([np.ones(128),energy,Bc.max(0)]),
    "energy and output common mode":np.column_stack([np.ones(128),energy,Bc.mean(0)]),
}
for name,N in nuisances.items():
    X=np.column_stack([N,P.T])
    coef=np.linalg.lstsq(X,A.mean(1),rcond=None)[0]
    beta=coef[-12:]
    lam=(C@beta)/(C*C).sum(1)
    delta=-(lam@(C@Bc))
    print(name,"contrast coefficients",lam,"residual std",np.std(A.mean(1)-X@coef),
          "delta mean/std/range",delta.mean(),delta.std(),delta.min(),delta.max())
# Compare the independent bias-tensor association with the same contrasts.
X=np.column_stack([np.ones(128),energy,P.T])
coef=np.linalg.lstsq(X,b,rcond=None)[0]
print("bias-derived contrast coefficients",(C@coef[-12:])/(C*C).sum(1))
print("bias residual std",np.std(b-X@coef))
np.savez("/work/drift_stats.npz",ds=ds,dt=dt,f=f,Bc=Bc,C=C,energy=energy)
