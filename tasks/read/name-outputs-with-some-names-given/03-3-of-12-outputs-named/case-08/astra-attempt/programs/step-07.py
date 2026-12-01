# WHY: Estimate channel scales by nonnegative least squares between convolution weights and folded biases, then use those scales in weight-only alignment.
import numpy as np
from scipy.optimize import nnls
np.set_printoptions(precision=3,suppress=True,linewidth=170)

def mean_matrix(i):
    t=np.asarray(W[f"conv{i}_w"],float)
    kh,kw=t.shape[2:]
    if i==1: n,st,dh,dw,ph,pw=64,2,1,1,1,2
    elif i==2: n,st,dh,dw,ph,pw=32,2,1,1,2,1
    elif i==3: n,st,dh,dw,ph,pw=16,1,2,2,2,2
    elif i==4: n,st,dh,dw,ph,pw=8,1,1,1,1,1
    elif i==5: n,st,dh,dw,ph,pw=8,1,1,1,0,3
    else: n,st,dh,dw,ph,pw=8,1,1,1,3,0
    oh=(n+2*ph-dh*(kh-1)-1)//st+1
    ow=(n+2*pw-dw*(kw-1)-1)//st+1
    wy=np.array([np.mean((np.arange(oh)*st-ph+a*dh>=0)&(np.arange(oh)*st-ph+a*dh<n)) for a in range(kh)])
    wx=np.array([np.mean((np.arange(ow)*st-pw+a*dw>=0)&(np.arange(ow)*st-pw+a*dw<n)) for a in range(kw)])
    M=np.einsum("oiyx,y,x->oi",t,wy,wx)
    if i==4:
        full=np.zeros((96,96))
        for g in range(4): full[g*24:(g+1)*24,g*24:(g+1)*24]=M[g*24:(g+1)*24]
        M=full
    return M
K={i:mean_matrix(i) for i in range(1,7)}
mu={}
for i in range(2,7):
    M=K[i]; b=np.asarray(W[f"conv{i}_b"],float)
    reg=.005*np.linalg.norm(M,ord=2)**2
    x,res=nnls(np.vstack([M,np.sqrt(reg)*np.eye(M.shape[1])]),np.r_[-b,np.sqrt(reg)*np.full(M.shape[1],.35)])
    mu[i-1]=np.maximum(x,.03)
    print("scale at input of conv",i,"quantiles",np.quantile(x,[0,.1,.5,.9,1]),"relative residual",np.linalg.norm(M@x+b)/np.linalg.norm(b))
print("conv1 channel scales",np.round(mu[1],3))
print("RGB bias-alignment coefficient",np.linalg.lstsq(K[1],-np.asarray(W["conv1_b"]),rcond=None)[0])
F=np.asarray(W["fc2_w"]); F=F-F.mean(0)
matrices=[np.asarray(W["fc1_w"]),K[6],K[5],np.eye(96)+K[4],K[3],K[2]]
scales=[np.ones(128),mu[5],mu[4],mu[3],mu[2],mu[1]]
results={}
for powr in [0.,1.,2.]:
    for recenter in [False,True]:
        R=F.copy()
        for mat,s in zip(matrices,scales):
            R=np.maximum(R,0)@mat
            R*=s[None,:]**powr
            if recenter: R-=R.mean(0)
            R/=np.linalg.norm(R)
        C=R@K[1]
        C/=np.sqrt(np.mean(C*C))
        label=f"{powr}_{recenter}"
        results[label]=R
        print("\nscale power",powr,"recenter",recenter,"[R,G,B,R-B,brightness]")
        print(np.round(np.column_stack([C,C[:,0]-C[:,2],C.sum(1)]),3))
np.savez("/work/bias_scales.npz",**{f"mu{i}":v for i,v in mu.items()},**{f"K{i}":v for i,v in K.items()},**results)
