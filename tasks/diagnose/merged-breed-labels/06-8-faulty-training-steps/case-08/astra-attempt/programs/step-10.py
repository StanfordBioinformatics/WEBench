# WHY: Test robustness of the weight-only hypothesis ranking to subsets of input-channel and hidden-unit weights.
import numpy as np, itertools, collections
z=np.load("/work/weights.npz")
A=z["fc1_w"]; B=z["fc2_w"]; K=z["conv6_w"].reshape(128,-1)
K/=np.linalg.norm(K,axis=1,keepdims=True)
C=K@K.T
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
hyp=np.array([x for x in itertools.product(*[[-1]+g for g in groups]) if x!=(-1,-1,-1)])
e=np.ones(128); q=z["attn_q"]; b=z["conv6_b"]
ix=np.triu_indices(128,1)
N=[C[ix], (C@C)[ix], (C@C@C)[ix]]
for j,v in enumerate([e,q,b]):
    for w in [e,q,b][:j+1]: N.append((np.outer(v,w)+np.outer(w,v))[ix])
N=np.column_stack(N)
rng=np.random.default_rng(735)
out={}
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
    for kind in ["channel-subsets","hidden-subsets"]:
        scores=[]
        for rep in range(100):
            if kind=="channel-subsets":
                channels=np.zeros(128,dtype=bool)
                channels[rng.choice(128,96,replace=False)]=True
                use=channels[ix[0]] & channels[ix[1]]
                AA=A; UU=U
            else:
                hidden=rng.choice(128,96,replace=False)
                use=np.ones(len(ix[0]),dtype=bool)
                AA=A[hidden]; UU=U[:,hidden]
            gg=(AA.T@AA)[ix][use]
            nn=N[use]
            QQ=np.linalg.qr(nn)[0]
            yy=gg-QQ@(QQ.T@gg)
            P=UU@AA
            TT=(P[:,ix[0]]+P[:,ix[1]]).T[use]
            TT-=QQ@(QQ.T@TT)
            yt=yy@TT; tt=np.sum(TT*TT,axis=0)
            alpha=np.clip(yt/tt,0,.008)
            improvement=2*alpha*yt-alpha**2*tt
            scores.append(improvement)
        scores=np.array(scores)
        best=np.argmax(scores,axis=1)
        print("pref",pref,kind,"top-frequency",collections.Counter(map(tuple,hyp[best])).most_common(8))
        for g in range(3):
            print("group",g,collections.Counter(hyp[best,g]).most_common())
        # Conditional comparison for the main A=1, C=8 finding.
        ids=np.where((hyp[:,0]==1)&(hyp[:,2]==8))[0]
        cbest=ids[np.argmax(scores[:,ids],axis=1)]
        print("conditional B",collections.Counter(hyp[cbest,1]).most_common())
        trueidx=np.where(np.all(hyp==[1,-1,8],axis=1))[0][0]
        margins=scores[:,trueidx]-np.max(np.delete(scores,trueidx,axis=1),axis=1)
        print("main-candidate margin quantiles",np.round(np.quantile(margins,[0,.1,.5,.9,1]),5))
        out[f"{pref}_{kind}"]=scores
np.savez("/work/weight_subset_scores.npz",hyp=hyp,**out)
