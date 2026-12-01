# WHY: Decompose only output weights into within-group contrasts and the common merged-name contrast.
import numpy as np
z=np.load("/work/weights.npz")
A=z["fc1_w"]; b=z["fc1_b"]; B=z["fc2_w"]; d=z["fc2_b"]
src=[[0,1,3],[2,7,8],[4,5,9]]
dst=[6,10,11]
S=np.array([B[s].mean(0) for s in src])
D=B[dst]
R=D-S
r=R.mean(0)
C=B-B.mean(0)
print("group destination-minus-source means/std/norm:")
for g in range(3):
    print(g,R[g].mean(),R[g].std(),np.linalg.norm(R[g]),
          np.quantile(R[g],[0,.05,.25,.5,.75,.95,1]))
print("group contrast correlations\n",np.corrcoef(R))
print("shared contrast quantiles",np.quantile(r,[0,.01,.05,.1,.25,.5,.75,.9,.95,.99,1]))
print("fraction positive",np.mean(r>0),"mean/std",r.mean(),r.std())
print("shared contrast energy, constant energy",np.sum(r*r),128*r.mean()**2)
print("shared contrast top units")
for i in np.argsort(r)[::-1][:25]:
    print(i, "r",round(r[i],5),"group contrasts",np.round(R[:,i],5),
          "fc1 mean/bias",round(A[i].mean(),5),round(b[i],5),
          "fc2 weights",np.round(B[:,i],4))
print("row moments after output-column centering")
for j in range(12):
    print(j, *np.round([C[j].mean(),np.median(C[j]),C[j].std(),
                        np.mean((C[j]-C[j].mean())**3)/C[j].std()**3],5))
print("fc1 rowmean vs rowmedian diff", np.quantile(A.mean(1)-np.median(A,axis=1),[0,.05,.25,.5,.75,.95,1]))
print("fc1 correlations with trunk weight-derived vectors")
for name,v in [("conv6 bias",z["conv6_b"]),("conv6 rownorm",np.linalg.norm(z["conv6_w"].reshape(128,-1),axis=1)),
               ("attention",z["attn_q"]),("conv6 weight-sum",z["conv6_w"].reshape(128,-1).sum(1))]:
    v=v-v.mean()
    p=A@v/np.linalg.norm(v)
    print(name,"rowmean corr",np.corrcoef(A.mean(1),p)[0,1],
          "bias corr",np.corrcoef(b,p)[0,1],"shared-output-contrast corr",np.corrcoef(r,p)[0,1])
