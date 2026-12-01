# WHY: Cluster weight-update statistics, not network behavior, to infer compact task-carrying supports.
import numpy as np
from scipy.special import logsumexp
w=np.load("/work/source_weights.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)

def gmm2(X, initial_score):
    n,d=X.shape
    med=np.median(X,axis=0)
    scale=np.maximum(np.std(X,axis=0),1e-6)
    Z=np.clip((X-med)/scale,-4,4)
    r=np.zeros((n,2))
    ii=np.argsort(initial_score)
    r[ii[:n//2],0]=1; r[ii[n//2:],1]=1
    prev=-np.inf
    for it in range(200):
        nk=r.sum(0)+1e-10
        pi=nk/n
        mu=(r.T@Z)/nk[:,None]
        cov=[]
        ll=[]
        for k in range(2):
            z=Z-mu[k]
            C=(z.T*r[:,k])@z/nk[k]+0.03*np.eye(d)
            cov.append(C)
            _,ld=np.linalg.slogdet(C)
            ll.append(np.log(pi[k])-.5*(ld+np.sum(z*np.linalg.solve(C,z.T).T,axis=1)+d*np.log(2*np.pi)))
        ll=np.stack(ll,1); lz=logsumexp(ll,axis=1); r=np.exp(ll-lz[:,None])
        if abs(lz.sum()-prev)<1e-7: break
        prev=lz.sum()
    active=int(np.argmax((r.T@initial_score)/r.sum(0)))
    return r[:,active],mu,cov,it

results={}
for layer in ["conv6","fc1"]:
    X=[]; initial=[]
    for s in ["A","B"]:
        d1=w[s+"_fc1_w"]-w["base_fc1_w"]
        if layer=="conv6":
            d=(w[s+"_conv6_w"]-w["base_conv6_w"]).reshape(128,-1)
            inc=np.linalg.norm(np.maximum(d,0),axis=1)
            out=np.linalg.norm(d1,axis=0)
            db=w[s+"_conv6_b"]-w["base_conv6_b"]
            nr=np.linalg.norm(w[s+"_fc1_w"],axis=0)/np.linalg.norm(w["base_fc1_w"],axis=0)
            features=np.stack([np.log1p(out/.25),np.log1p(inc/.15),db,np.log(nr)],1)
            initial.append(np.hypot(inc,out))
        else:
            d=d1; dn=np.linalg.norm(d,axis=1)
            nr=np.linalg.norm(w[s+"_fc1_w"],axis=1)/np.linalg.norm(w["base_fc1_w"],axis=1)
            db=w[s+"_fc1_b"]-w["base_fc1_b"]
            head=w[s+"_fc2_w"]-w[s+"_fc2_w"].mean(0)
            hn=np.linalg.norm(head,axis=0)
            features=np.stack([np.log1p(dn/.2),np.log(nr),db,np.log1p(hn/.1)],1)
            initial.append(dn)
        X.append(features)
    probs,mu,cov,it=gmm2(np.concatenate(X),np.concatenate(initial))
    print("\nLAYER",layer,"iterations",it,"standardized cluster means",mu)
    for j,s in enumerate(["A","B"]):
        prob=probs[128*j:128*(j+1)]
        ix=np.argsort(-prob)
        print(s,"posterior count >.5",int((prob>.5).sum()),"sorted posterior",np.round(prob[ix],3))
        print(s,"top64",np.sort(ix[:64]))
        print(s,"border ranks50-75",[(int(i),round(prob[i],4)) for i in ix[50:75]])
        results[s+"_"+layer+"_prob"]=prob
np.savez("/work/weight_cluster_supports.npz",**results)
