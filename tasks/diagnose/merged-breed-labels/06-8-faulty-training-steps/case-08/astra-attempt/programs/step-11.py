# WHY: Check whether the weight-only diagnosis depends on convolution normalization, spatial aggregation, or alignment nuisance terms.
import numpy as np, itertools, collections
z=np.load("/work/weights.npz")
A=z["fc1_w"]; B=z["fc2_w"]; K=z["conv6_w"]
F=K.reshape(128,-1); S=K.sum(axis=(2,3))
G=A.T@A; e=np.ones(128); q=z["attn_q"]; b=z["conv6_b"]
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
hyp=np.array([x for x in itertools.product(*[[-1]+g for g in groups]) if x!=(-1,-1,-1)])
main=np.where(np.all(hyp==[1,-1,8],axis=1))[0][0]
ix=np.triu_indices(128,1)
raw=F@F.T
norm=raw/np.sqrt(np.outer(np.diag(raw),np.diag(raw)))
summed=S@S.T; summed/=np.sqrt(np.outer(np.diag(summed),np.diag(summed)))
Cs={"raw":raw,"normalized":norm,
    "matched-diagonal":norm*np.sqrt(np.outer(np.diag(G),np.diag(G))),
    "spatial-summed":summed}
Ds={}
for pref in [0,0.3]:
    p=np.ones_like(B) if pref==0 else pref+np.maximum(B,0)/B.std()
    ds=[]
    for hh in hyp:
        d=np.zeros(128)
        for g,t in zip(groups,hh):
            if t>=0: d+=np.sum(p[g]*(B[t]-B[g]),axis=0)
        ds.append(d)
    ds=np.array(ds)
    U=np.tanh(ds/(ds.std(axis=1,keepdims=True)+1e-12))
    P=U@A
    Ds[pref]=(P[:,ix[0]]+P[:,ix[1]]).T
wins=[]
for cname,C in Cs.items():
    for degree in [1,3]:
        for nuisance in ["constant","q+b"]:
            dirs=[e] if nuisance=="constant" else [e,q,b]
            ns=[np.linalg.matrix_power(C,i)[ix] for i in range(1,degree+1)]
            for j,v in enumerate(dirs):
                for w in dirs[:j+1]: ns.append((np.outer(v,w)+np.outer(w,v))[ix])
            Q=np.linalg.qr(np.column_stack(ns))[0]
            y=G[ix]-Q@(Q.T@G[ix])
            for pref,T0 in Ds.items():
                T=T0-Q@(Q.T@T0)
                yt=y@T; tt=np.sum(T*T,axis=0)
                alpha=np.clip(yt/tt,0,.008)
                score=2*alpha*yt-alpha**2*tt
                order=np.argsort(score)[::-1]
                wins.append(tuple(hyp[order[0]]))
                rank=int(np.where(order==main)[0][0])+1
                print(cname,degree,nuisance,pref,"best",tuple(hyp[order[0]]),
                      "main rank",rank,"main margin",round(score[main]-np.max(np.delete(score,main)),5))
print("winner counts",collections.Counter(wins))
