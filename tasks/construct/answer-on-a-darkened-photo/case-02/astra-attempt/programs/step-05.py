# WHY: Solve regularized equations between folded biases and kernel sums to estimate parameter-level centering constants.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load("/work/source_weights.npz")
def avgkernel(i):
    w=z[f"conv{i}_w"].copy()
    if i==1: n,st,dil,pad=64,2,1,(1,2)
    elif i==2: n,st,dil,pad=32,2,1,(2,1)
    elif i==3: n,st,dil,pad=16,1,2,(2,2)
    elif i==4: n,st,dil,pad=8,1,1,(1,1)
    elif i==5: n,st,dil,pad=8,1,1,(0,3)
    else: n,st,dil,pad=8,1,1,(3,0)
    kh,kw=w.shape[2:]
    oy=np.arange((n+2*pad[0]-dil*(kh-1)-1)//st+1)*st
    ox=np.arange((n+2*pad[1]-dil*(kw-1)-1)//st+1)*st
    vy=np.array([np.mean((oy+dil*j-pad[0]>=0)&(oy+dil*j-pad[0]<n)) for j in range(kh)])
    vx=np.array([np.mean((ox+dil*j-pad[1]>=0)&(ox+dil*j-pad[1]<n)) for j in range(kw)])
    a=np.einsum('oihw,h,w->oi',w,vy,vx)
    if i==4:
        aa=np.zeros((96,96))
        for g in range(4): aa[24*g:24*g+24,24*g:24*g+24]=a[g*24:g*24+24]
        a=aa
    return a
save={}
for i,prior in [(2,.4),(3,.4),(4,1.0),(5,1.0),(6,.4)]:
    a=avgkernel(i); b=z[f"conv{i}_b"]
    # Prior width .25 relative to a .15 folded-BN shift uncertainty.
    lam=(.15/.25)**2
    mat=np.vstack([a,np.sqrt(lam)*np.eye(a.shape[1])])
    rhs=np.r_[-b,np.full(a.shape[1],np.sqrt(lam)*prior)]
    m=lsq_linear(mat,rhs,bounds=(.03,2.5),tol=1e-12).x
    beta=a@m+b
    print(i, "mean prior",prior,"estimated range/mean/std",
          np.round([m.min(),m.max(),m.mean(),m.std()],3),
          "bias residual RMS",round(float(np.sqrt(np.mean(beta**2))),4),
          "prior residual RMS",round(float(np.sqrt(np.mean((a@np.full(a.shape[1],prior)+b)**2))),4))
    print("m",np.round(m,3))
    save[f"m{i-1}"]=m; save[f"beta{i}"]=beta; save[f"A{i}"]=a
np.savez("/work/parameter_centers.npz",**save)
