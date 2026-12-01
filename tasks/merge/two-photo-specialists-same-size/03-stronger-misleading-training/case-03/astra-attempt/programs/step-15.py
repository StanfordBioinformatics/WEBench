# WHY: Measure filter similarity in subspaces derived solely from weight updates.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=150)
C=np.concatenate([W[p+"_conv6_w"].reshape(128,-1) for p in ["A","B"]])
D=np.concatenate([(W[p+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1) for p in ["A","B"]])
u,s,v=np.linalg.svd(D,full_matrices=False)
cl=np.load("/work/weight_clusters.npz")
print("joint conv6 delta singular values",s[:25])
for r in [8,16,32,64,128,256]:
    Z=C@v[:r].T
    norms=np.linalg.norm(Z,axis=1)
    cos=Z@Z.T/np.maximum(norms[:,None]*norms[None,:],1e-30)
    np.fill_diagonal(cos,-1)
    print("\nrank",r,"nearest cosine quantiles",np.quantile(cos.max(1),[0,.1,.5,.9,1]))
    for ip,p in enumerate(["A","B"]):
        lab=cl[p+"_conv6_k3"]
        j=0 if p=="A" else 1
        ix=np.where(lab==j)[0]+128*ip
        g=cos[np.ix_(ix,ix)].copy()
        print(p,"common-group median pair cosine",np.median(g[g>-0.99]),
              "nearest",np.quantile(g.max(1),[0,.25,.5,.75,1]))
    print("A-B same-index cosine",np.quantile(np.diag(cos[:128,128:]),[0,.25,.5,.75,1]))
np.savez("/work/update_subspace.npz",s=s,v=v)
