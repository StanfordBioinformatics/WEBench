# WHY: Assess robustness of weight-derived factor descriptors across a fixed grid of algebraic regularizers and kernel-averaging conventions, not against network behavior.
import numpy as np
from scipy.optimize import nnls
np.set_printoptions(precision=3,suppress=True,linewidth=180)
W=np.load("/work/source_weights.npz")
A=W["fc2_w"]-W["fc2_w"].mean(0)
def matrix(l,spatial,norm):
    if l==7:z=W["fc1_w"].copy()
    else:
        k=W[f"conv{l}_w"];kh,kw=k.shape[2:]
        yy=np.arange(kh)-(kh-1)/2;xx=np.arange(kw)-(kw-1)/2
        if spatial=="uniform": s=np.ones((kh,kw))
        elif spatial=="coverage":
            size=8 if l>=4 else 16 if l==3 else 32
            dil=2 if l==3 else 1
            s=(1-np.abs(yy*dil)/size)[:,None]*(1-np.abs(xx*dil)/size)[None,:]
        elif spatial=="central":
            s=np.exp(-.5*((yy[:,None]/max(kh/2,1))**2+(xx[None,:]/max(kw/2,1))**2))
        z=np.einsum("oiyx,yx->oi",k,s)
        if l==4:
            q=np.eye(96)
            for g in range(4):q[g*24:(g+1)*24,g*24:(g+1)*24]+=z[g*24:(g+1)*24]
            z=q
    if norm:z/=np.linalg.norm(z,axis=1,keepdims=True)+1e-9
    return z
K=W["conv1_w"];dc=K.sum((2,3));lum=K.sum(1)
sp=np.linalg.norm((K-K.mean((2,3),keepdims=True)).reshape(32,-1),axis=1)
select=np.sum(dc*dc,1)/(np.sum(dc*dc,1)+15*sp**2)
desc=np.c_[(dc[:,0]-dc[:,2])*np.sqrt(select),
           np.linalg.norm((lum-lum.mean((1,2),keepdims=True)).reshape(32,-1),axis=1)]
desc/=np.linalg.norm(desc,axis=0)
pairs=[(0,7),(1,4),(2,3),(5,6)]
records=[]
for spatial in ["uniform","coverage","central"]:
    for norm in [False,True]:
        mats=[matrix(l,spatial,norm) for l in [7,6,5,4,3,2]]
        print("mode",spatial,"row-normalized",norm)
        for lam in [.04,.06,.08,.1,.15,.2,.3,.4]:
            d=A.copy()
            for z in mats:
                s=np.linalg.svd(z,compute_uv=False)[0]
                Z=np.concatenate([z,np.sqrt(lam)*s*np.eye(z.shape[1])])
                b=np.concatenate([d,np.zeros((8,z.shape[1]))],axis=1)
                d=np.array([nnls(Z,bj,maxiter=10000)[0] for bj in b])
                d-=d.mean(0,keepdims=True)
                d/=np.linalg.norm(d,axis=1,keepdims=True)+1e-12
            attrs=d@desc
            dif=np.array([attrs[a]-attrs[b] for a,b in pairs])
            print(lam,"pair warmth differences",np.round(dif[:,0],3),
                  "texture differences",np.round(dif[:,1],3))
            records.append((spatial,norm,lam,d,attrs,dif))
np.savez("/work/factor_robustness.npz",
         directions=np.stack([r[3] for r in records]),
         attributes=np.stack([r[4] for r in records]),
         pair_differences=np.stack([r[5] for r in records]),
         lambdas=np.array([r[2] for r in records]))
