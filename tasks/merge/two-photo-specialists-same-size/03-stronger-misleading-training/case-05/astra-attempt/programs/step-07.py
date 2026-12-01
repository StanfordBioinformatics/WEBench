# WHY: Fit Gaussian mixtures to weight-update coordinates only, to detect structured regularization groups.
import numpy as np
from scipy.special import logsumexp
np.set_printoptions(precision=4,suppress=True,linewidth=180)

def gmm(x,k,seed):
    rng=np.random.default_rng(seed)
    n,d=x.shape
    means=x[rng.choice(n,k,replace=False)].copy()
    cov=np.repeat((np.cov(x.T)+1e-6*np.eye(d))[None],k,axis=0)
    mix=np.ones(k)/k
    last=-np.inf
    for it in range(300):
        logs=[]
        for j in range(k):
            v=x-means[j]
            sign,ld=np.linalg.slogdet(cov[j])
            logs.append(np.log(mix[j])-0.5*(d*np.log(2*np.pi)+ld+np.sum((v@np.linalg.inv(cov[j]))*v,axis=1)))
        logs=np.stack(logs,axis=1)
        den=logsumexp(logs,axis=1)
        resp=np.exp(logs-den[:,None])
        ll=den.sum()
        if ll-last<1e-8 and it>5: break
        last=ll
        count=resp.sum(axis=0)+1e-9
        mix=count/count.sum()
        means=(resp.T@x)/count[:,None]
        for j in range(k):
            v=x-means[j]
            cov[j]=(v.T*resp[:,j])@v/count[j]+1e-5*np.eye(d)
    return ll,means,cov,resp
save={}
for name in ["conv6_w","fc1_w"]:
    for s in ["A","B"]:
        d=(W[s+"_"+name]-W["base_"+name]).reshape(128,-1)
        u,sv,vt=np.linalg.svd(d,full_matrices=False)
        coords=d@vt[:3].T
        print("\n",s,name,"top sv",sv[:8])
        best=None
        for k in [2,3,4]:
            result=max([gmm(coords,k,seed) for seed in range(12)],key=lambda t:t[0])
            ll,means,cov,resp=result
            bic=-2*ll+(k*(3+6)+k-1)*np.log(128)
            print("k",k,"BIC",bic,"counts",np.bincount(resp.argmax(axis=1),minlength=k))
            print("centres",means,"cov trace",np.trace(cov,axis1=1,axis2=2))
            if k==3:
                save[s+"_"+name+"_coords"]=coords
                save[s+"_"+name+"_membership"]=resp
                save[s+"_"+name+"_directions"]=vt[:3]
                for j in range(k):
                    print("cluster",j,"indices",np.flatnonzero(resp.argmax(axis=1)==j))
np.savez("/work/weight_clusters.npz",**save)
