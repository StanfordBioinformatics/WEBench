# WHY: Compare independent merge-group weight displacements and their alignment with head weights.
import numpy as np
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; b=D["fc1_b"]; B=D["fc2_w"]; c=D["fc2_b"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
dg=B[5]-B[[1,2,11]].mean(0)
dc=B[9]-B[[4,8,10]].mean(0)
u=B[[0,3,6,7]].mean(0)
s=(dg+dc)/2
print("row weight quantiles\n",np.quantile(B,[0,.05,.25,.5,.75,.95,1],axis=1).T)
print("merge gap dog/cat means/std",dg.mean(),dc.mean(),dg.std(),dc.std())
print("gap cosine",dg@dc/(np.linalg.norm(dg)*np.linalg.norm(dc)),"correlation",np.corrcoef(dg,dc)[0,1])
print("gap sum stats",np.quantile(s,[0,.05,.25,.5,.75,.95,1]))
X=np.c_[np.ones(128),A.sum(1),np.linalg.norm(A,axis=1),b]
for name,y in [("dog",dg),("cat",dc),("average",s),("unaffected",u)]:
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    print(name,"weight-to-weight regression coefficients",coef,"residual std",np.std(y-X@coef))
print("s dot each B row", B@s)
print("s A norm",np.linalg.norm(s@A),"s norm",np.linalg.norm(s))
print("dg-dc A norm",np.linalg.norm((dg-dc)@A),"dg-dc norm",np.linalg.norm(dg-dc))
print("weight correlations of group gaps with A summaries", np.corrcoef(np.r_[dg[None],dc[None],A.sum(1)[None],b[None],np.linalg.norm(A,axis=1)[None]]))
for inds in [[1,2,11],[4,8,10],[0,3,6,7]]:
    print("pairwise contrasts",inds)
    for ii,i in enumerate(inds):
        for j in inds[:ii]:
            v=B[i]-B[j]
            print(i,j,"norm",np.linalg.norm(v),"A gain",np.linalg.norm(v@A)/np.linalg.norm(v),"mean",v.mean(),"bias diff",c[i]-c[j])
print("group gap vectors\n",np.c_[dg,dc,s])
