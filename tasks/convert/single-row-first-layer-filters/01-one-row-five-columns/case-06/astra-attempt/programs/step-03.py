# WHY: Compare coefficient-only projection and norm calibration, and inspect folded-BN scale consistency.
import numpy as np
from scipy.optimize import minimize
z=np.load("/work/source_weights.npz")
w=z["conv1_w"]
b=z["conv1_b"]
wf=w.reshape(32,45)
dc=w.sum(axis=(2,3))
D=np.c_[np.ones(32),dc]
coef=np.linalg.lstsq(D,b,rcond=None)[0]
print("Bias-vs-DC coefficient fit: intercept and RGB coefficients:",coef)
print("Residual bias RMS:", np.sqrt(np.mean((D@coef-b)**2)))
xy=np.array([(y,x) for y in [-1,0,1] for x in [-2,-1,0,1,2]])
dist=np.linalg.norm(xy[:,None]-xy[None,:],axis=-1)
n2=np.linalg.norm(z["conv2_w"].transpose(1,0,2,3).reshape(32,-1),axis=1)
def covs(par):
    rho,cc,power=par
    sp=np.exp(np.log(rho)*dist**power)
    color=(1-cc)*np.eye(3)+cc*np.ones((3,3))
    return sp,color,np.kron(color,sp)
def objective(par,ref):
    C=covs(par)[2]
    v=np.einsum("oi,ij,oj->o",wf,C,wf)
    a=.5*np.log(v)-np.log(ref)
    return np.mean((a-a.mean())**2)
for name,ref in [("equal coefficient metric norms",np.ones(32)),("norms proportional to conv2 column norms",n2)]:
    fit=minimize(objective,[.9,.92,1.],args=(ref,),bounds=[(.6,.995),(.6,.995),(.4,1.9)],
                 method="Nelder-Mead",options={"maxiter":3000,"xatol":1e-9})
    print(name,": rho, colour correlation, spatial power =",np.round(fit.x,6),"log-norm spread =",np.sqrt(fit.fun))

# Compare DC-preserving mappings with equal source and target coefficient metric norms.
for par in [[.9,.9,1.],[.9,.95,1.],[.95,.9,1.]]:
    sp,color,C=covs(par)
    ix=np.arange(5,10)
    S=sp[np.ix_(ix,ix)]
    # This is a kernel-coordinate projection, never an evaluation on image data.
    T=np.linalg.solve(S,sp[ix,:])
    wp=w.reshape(32,3,15)@T.T
    wp+=(dc-wp.sum(axis=2))[:,:,None]/5
    ws=w.sum(axis=2)
    Ct=np.kron(color,S)
    v=np.einsum("oi,ij,oj->o",wf,C,wf)
    cross=np.kron(color,sp[:,ix])
    print("\nMetric parameters:",par)
    for name,base in [("row-sum",ws),("DC-preserving projection",wp)]:
        d=np.repeat(dc[:,:,None]/5,5,axis=2).reshape(32,15)
        r=base.reshape(32,15)-d
        aa=np.einsum("oi,ij,oj->o",r,Ct,r)
        bb=2*np.einsum("oi,ij,oj->o",d,Ct,r)
        c=np.einsum("oi,ij,oj->o",d,Ct,d)-v
        discriminant=bb*bb-4*aa*c
        scale=(-bb+np.sqrt(np.maximum(discriminant,0)))/(2*aa)
        new=d+scale[:,None]*r
        vnew=np.einsum("oi,ij,oj->o",new,Ct,new)
        co=np.einsum("oi,ij,oj->o",wf,cross,new)/np.sqrt(v*vnew)
        print(name, "highpass gains:",np.round(scale,3))
        print(name, "metric alignment:",np.round(co,3))
        print("Infeasible energy equalities:",np.where(discriminant<0)[0])
