# WHY: Cluster paired weight geometry only; these models will guide algebraic folding, not behavioral fitting.
import numpy as np
from scipy.special import logsumexp
np.set_printoptions(precision=3,suppress=True,linewidth=180)
code = r'''
import numpy as np
from scipy.special import logsumexp
def gmm(x,k,seed=0,floor=0.002,maxiter=400):
    rng=np.random.default_rng(seed); n,d=x.shape
    means=x[rng.choice(n,k,replace=False)].copy()
    cov=np.repeat((np.cov(x.T)+floor*np.eye(d))[None],k,axis=0)
    mix=np.ones(k)/k; last=-np.inf
    for it in range(maxiter):
        logs=[]
        for j in range(k):
            v=x-means[j]
            ld=np.linalg.slogdet(cov[j])[1]
            logs.append(np.log(mix[j])-0.5*(d*np.log(2*np.pi)+ld+np.sum((v@np.linalg.inv(cov[j]))*v,axis=1)))
        logs=np.stack(logs,axis=1); den=logsumexp(logs,axis=1)
        resp=np.exp(logs-den[:,None]); ll=den.sum()
        if ll-last<1e-7 and it>5: break
        last=ll; count=resp.sum(axis=0)+1e-8
        mix=count/count.sum(); means=(resp.T@x)/count[:,None]
        for j in range(k):
            v=x-means[j]
            cov[j]=(v.T*resp[:,j])@v/count[j]+floor*np.eye(d)
    return ll,means,cov,resp
def best_gmm(x,k,nseed=24):
    return max([gmm(x,k,seed) for seed in range(nseed)],key=lambda t:t[0])
'''
open("/work/weight_gmm.py","w").write(code)
exec(code)
old=np.load("/work/weight_scores.npz")
save={}
for s in ["A","B"]:
    D6=(W[s+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    D1=W[s+"_fc1_w"]-W["base_fc1_w"]
    _,_,v6=np.linalg.svd(D6,full_matrices=False)
    f6=np.column_stack([D6@v6[:2].T,
                       np.log(np.linalg.norm(W[s+"_fc1_w"],axis=0)/np.linalg.norm(W["base_fc1_w"],axis=0)),
                       np.log(np.linalg.norm(D1,axis=0))])
    _,_,v1=np.linalg.svd(D1,full_matrices=False)
    out=W[s+"_fc2_w"]-W[s+"_fc2_w"].mean(axis=0,keepdims=True)
    f1=np.column_stack([D1@v1[:3].T,
                       np.log(np.linalg.norm(W[s+"_fc1_w"],axis=1)/np.linalg.norm(W["base_fc1_w"],axis=1)),
                       np.log(np.linalg.norm(out,axis=0))])
    for name,features in [("conv6",f6),("fc1",f1)]:
        mean=features.mean(axis=0); scale=features.std(axis=0)
        x=(features-mean)/scale
        print("\n",s,name)
        for k in ([3,4,5] if name=="conv6" else [2,3]):
            ll,centers,cov,p=best_gmm(x,k)
            lab=p.argmax(axis=1)
            dim=x.shape[1]; params=k*(dim+dim*(dim+1)//2)+k-1
            bic=-2*ll+params*np.log(128)
            print("k",k,"BIC",bic,"counts",np.bincount(lab,minlength=k))
            print("raw centres",centers*scale+mean)
            print("covariance log determinants",[np.linalg.slogdet(a)[1] for a in cov])
            if (name=="conv6" and k==4) or (name=="fc1" and k==2):
                save[s+"_"+name+"_prob"]=p
                save[s+"_"+name+"_features"]=features
                save[s+"_"+name+"_cov"]=cov
                save[s+"_"+name+"_centers"]=centers*scale+mean
                for j in range(k): print("group",j,np.flatnonzero(lab==j))
np.savez("/work/joint_clusters.npz",**save)
