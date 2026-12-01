# WHY: Refine weight-only folding identities for convolution padding, then decompose the conv5 discrepancy in downstream weight directions.
import numpy as np
z=np.load("/work/weights.npz")
def occupancy(n,k,d=1):
    return 1-np.abs((np.arange(k)-k//2)*d)/n
def collapse(a,n,d=1):
    return np.einsum("oihw,h,w->oi",a,occupancy(n,a.shape[2],d),occupancy(n,a.shape[3],d))
for l,n,d in [(3,16,2),(4,8,1),(5,8,1),(6,8,1)]:
    A=collapse(z[f"conv{l}_w"],n,d); t=A.sum(1); b=z[f"conv{l}_b"]
    coef=np.linalg.lstsq(np.c_[np.ones(len(t)),t],b,rcond=None)[0]
    print("layer",l,"padding-adjusted fit",np.round(coef,4),
          "corr",round(np.corrcoef(t,b)[0,1],4),
          "resstd",round(np.std(b-np.c_[np.ones(len(t)),t]@coef),4))
A=collapse(z["conv5_w"],8); B=collapse(z["conv6_w"],8)
t=A.sum(1); b=z["conv5_b"]
C=z["fc2_w"]-z["fc2_w"].mean(0); F=z["fc1_w"]
D6=C@F
D={
"signed":D6@B,
"positive6":np.maximum(D6,0)@B,
"positivehead":np.maximum(np.maximum(C,0)@F,0)@B,
"positive5":np.maximum(D6@B,0),
"positiveall":np.maximum(np.maximum(np.maximum(C,0)@F,0)@B,0)
}
print("\nColumns class-direction coefficients, ridge .1, for mu=.45,.6,.75")
for name,V in D.items():
    V-=V.mean(0)
    V/=np.linalg.norm(V,axis=1)[:,None]
    V-=V.mean(1,keepdims=True)
    vals=[]
    for mu in [.45,.6,.75]:
        e=b+mu*t; e-=e.mean()
        gram=V@V.T
        coef=np.linalg.solve(gram+.1*np.eye(16),V@e)
        vals.append(coef)
    out=np.stack(vals,1)
    print(name); print(np.round(out,3))
    print("lowest", [np.argsort(out[:,k])[:3].tolist() for k in range(3)])
np.savez("/work/padding_analysis.npz",A=A,B=B,t=t,b=b,**D)
