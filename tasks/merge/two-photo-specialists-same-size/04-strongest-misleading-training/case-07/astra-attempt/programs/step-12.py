# WHY: Infer regimes and analyze compression using only source weights; no behavior enters this calculation.
import numpy as np
from scipy.special import logsumexp
D=np.load("/work/source.npz")
def mixture(X, means, covs, priors, floor, steps=80):
    means=np.array(means,float); covs=np.array(covs,float); priors=np.array(priors,float)
    for it in range(steps):
        lp=[]
        for k in range(3):
            E=X-means[k]
            sign,ld=np.linalg.slogdet(covs[k])
            lp.append(np.log(priors[k])-.5*(ld+np.sum((E@np.linalg.inv(covs[k]))*E,axis=1)))
        lp=np.array(lp).T
        r=np.exp(lp-logsumexp(lp,axis=1,keepdims=True))
        mass=r.sum(axis=0)
        priors=(mass+2)/(len(X)+6)
        means=(r.T@X)/mass[:,None]
        for k in range(3):
            E=X-means[k]
            covs[k]=(E.T*r[:,k])@E/mass[k]+np.diag(floor[k])
    return r,means,covs
masks={}
for s in ("A","B"):
    d=(D[s+"_conv6_w"]-D["base_conv6_w"]).reshape(128,-1)
    u,z,v=np.linalg.svd(d,full_matrices=False)
    q=u[:,:3]*z[:3]
    if v[0].sum()<0: q[:,0]*=-1
    if v[1].sum()>0: q[:,1]*=-1
    sd=np.array([[.16,.07,.22],[.13,.10,.15],[.6,.3,.5]])
    r,mu,cov=mixture(q,[[-1.15,-.09,0],[-.15,.44,0],[-.15,.03,0]],
                     [np.diag(t*t) for t in sd],[.4,.4,.2],
                     [[.003,.0005,.003],[.003,.002,.003],[.04,.01,.04]])
    lab=r.argmax(axis=1)
    print(s,"conv6 mixture means",np.round(mu,3))
    for k in range(3):
        ix=np.flatnonzero(lab==k); print(k,len(ix),ix.tolist())
        masks[s+"_c"+str(k)]=ix
    on=lab==0
    f=D[s+"_fc1_w"]; df=f-D["base_fc1_w"]
    score=f@on.astype(float)/np.sqrt(on.sum())
    norm=np.linalg.norm(df,axis=1)
    x=np.column_stack([norm,score])
    sd=np.array([[.10,.045],[.12,.10],[.16,.15]])
    r,mu,cov=mixture(x,[[.44,.24],[.30,-.18],[.76,.06]],
                     [np.diag(t*t) for t in sd],[.45,.15,.4],
                     [[.001,.0002],[.002,.001],[.004,.002]])
    lab=r.argmax(axis=1)
    print(s,"fc1 mixture means",np.round(mu,3))
    for k in range(3):
        ix=np.flatnonzero(lab==k); print(k,len(ix),ix.tolist())
        masks[s+"_h"+str(k)]=ix
    masks[s+"_fc1_post"]=r
    masks[s+"_conv6_post"]=None if False else on.astype(int)
np.savez("/work/weight_regimes.npz",**masks)
# Linear contribution to retained nonlinear fc1 preactivations and the centered output head.
blocks=[]
for s in ("A","B"):
    co=masks[s+"_c0"]; cn=masks[s+"_c2"]
    ho=masks[s+"_h0"]; hn=masks[s+"_h2"]
    C=D[s+"_conv6_w"][co].reshape(len(co),-1)
    F=D[s+"_fc1_w"]
    O=D[s+"_fc2_w"]; O=O-O.mean(axis=0,keepdims=True)
    L=O[:,ho]@F[ho]
    T=np.concatenate([F[hn][:,co],L[:,co]],axis=0)@C
    blocks.append(T)
    print(s,"nonlinear channels/units",len(cn),len(hn),"linear-map shape",T.shape)
T=np.concatenate(blocks)
sv=np.linalg.svd(T,compute_uv=False)
capacity=128-1-sum(len(masks[s+"_c2"]) for s in ("A","B"))
print("conv6 linear rank capacity",capacity,"singulars",np.round(sv,5))
print("weight Frobenius truncation error",np.linalg.norm(sv[capacity:])/np.linalg.norm(sv))
print("fc1 units required",15+sum(len(masks[s+"_h2"]) for s in ("A","B")))
