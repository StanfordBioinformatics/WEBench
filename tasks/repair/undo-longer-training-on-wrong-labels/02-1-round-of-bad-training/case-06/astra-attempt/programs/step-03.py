# WHY: Decompose the supplied head in known label-group directions and measure weight-space alignment only.
import numpy as np
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; B=D["fc2_w"]; b=D["fc1_b"]; c=D["fc2_b"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
cat=[0,1,3,6]; dog=[2,7,8,10]; keep=[4,5,9,11]
vectors={}
for nm,grp,tgt in [("cat",cat,1),("dog",dog,2)]:
    v=np.zeros(12);v[grp]=-1/3;v[tgt]=1;v/=np.linalg.norm(v);vectors[nm]=v
vectors["allfault"]=(vectors["cat"]+vectors["dog"])/np.sqrt(2)
vectors["catdog"]=(np.eye(12)[cat].sum(0)-np.eye(12)[dog].sum(0))/np.sqrt(8)
v=np.zeros(12);v[cat+dog]=1/8;v[keep]=-1/4;vectors["affected_keep"]=v/np.linalg.norm(v)
vectors["common"]=np.ones(12)/np.sqrt(12)
for nm,v in vectors.items():
    q=v@B
    ar=A.mean(1)
    print(nm, "B mean/std/norm",q.mean(),q.std(),np.linalg.norm(q),"Amean corr",np.corrcoef(q,ar)[0,1],
          "A projection norm",np.linalg.norm(q@A)/np.linalg.norm(q))
    print(" projected A mean/std", (q@A).mean(),(q@A).std())
print("group contrast covariance centered columns")
qs=np.array([v@B for v in vectors.values()])
print(list(vectors))
print(np.corrcoef(qs))
print("class pair difference norms")
for grp in [cat,dog,keep]:
    for i,j in [(i,j) for ii,i in enumerate(grp) for j in grp[ii+1:]]:
        q=B[i]-B[j]
        print(i,j,"norm",np.linalg.norm(q),"mean",q.mean(),"std",q.std(),
              "meanA corr",np.corrcoef(q,A.mean(1))[0,1])
# Inspect dominant incoming-head directions and their label-space alignment.
u,s,vt=np.linalg.svd(A,full_matrices=False)
for i in range(12):
    print("A sv",i,s[i],"constant alignment",vt[i].sum()/np.sqrt(128),
          "label projections",np.round(B@u[:,i],4))
# Weight-only correspondence to final trunk tensor.
T=D["conv6_w"].reshape(128,-1)
tu,ts,tvt=np.linalg.svd(T,full_matrices=False)
print("conv6 leading singular vals",ts[:20])
print("Amean/B contrast regressions")
X=np.stack([np.ones(128), A.mean(1), A.std(1), D["fc1_b"]],axis=1)
print(np.linalg.lstsq(X,B.T,rcond=None)[0])
