# WHY: Test a weight-only rank-one fault model for fc1, and measure how much it would alter existing discriminative weight structure.
import numpy as np
d=np.load("/work/head_stats.npz")
A,a,B,b,M=[d[k] for k in ["A","a","B","b","M"]]
c=A.mean(axis=1); Ac=A-c[:,None]
v=A.T@c/(c@c)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("fc1 candidate shared right factor quantiles",np.quantile(v,[0,.05,.25,.5,.75,.95,1]))
print("factor mean/std",v.mean(),v.std(),"negative count",np.sum(v<0))
print("constant correction norm",np.linalg.norm(c[:,None]*np.ones((1,128))))
print("additional regression correction norm",np.linalg.norm(c[:,None]*(v-1)[None,:]))
print("rowmean squared norm",c@c)
print("right factor\n",v)
print("fc1 column-centered norm quantiles",np.quantile(np.linalg.norm(Ac,axis=0),[0,.1,.5,.9,1]))
for name in ["conv6_w","conv6_b","attn_q"]:
    X=np.asarray(W[name])
    if X.ndim>1:
        z=X.reshape(X.shape[0],-1)
        for label,f in [("mean",z.mean(axis=1)),("norm",np.linalg.norm(z,axis=1))]:
            print(name,label,"correlation with right factor",np.corrcoef(f,v)[0,1])
    else:
        print(name,"correlation with right factor",np.corrcoef(X,v)[0,1])
print("head bias with c: regression",np.dot(a,c)/np.dot(c,c),"bias residual sd",np.std(a-c))
# Residual norm of the rowmean direction after restricting to the first k
# singular vectors: a diagnostic only, not network behavior.
u,s,vh=np.linalg.svd(Ac,full_matrices=False)
for k in [2,4,8,12,20,40,64,96]:
    print("k",k,"fraction c energy in fc1 centered top-left span",np.sum((u[:,:k].T@c)**2)/(c@c))
