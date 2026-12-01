# WHY: Analyze head feature selectivity and weight-space similarities, without evaluating inputs.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
Z=np.load("/work/source_weights.npz")
F=Z["fc1_w"]; b=Z["fc1_b"]; d=Z["fc2_w"][1]-Z["fc2_w"][0]
norm=np.linalg.norm(F,axis=1); Q=F/norm[:,None]
K=Q@Q.T
for sign in [1,-1]:
    inds=np.where(sign*d>0.15)[0]
    lab=fcluster(linkage(Q[inds],method="average",metric="cosine"),t=0.6,criterion="distance")
    print("SIGN",sign,"clusters")
    for c in np.unique(lab):
        ii=inds[lab==c]
        v=np.average(F[ii],axis=0,weights=np.abs(d[ii]))
        print("rows",ii.tolist(),"d_sum",round(float(d[ii].sum()),3),
              "features+",np.argsort(v)[-10:][::-1].tolist(),
              "values",np.round(np.sort(v)[-10:][::-1],3).tolist())
print("Feature dog/cat direct paths and trunk characteristics:")
v=d@F
C6=Z["conv6_w"].reshape(128,-1)
for j in np.argsort(v)[::-1]:
    print(int(j),"path",round(v[j],3),"posdog",round(float(d[d>0]@np.maximum(F[d>0,j],0)),3),
          "poscat",round(float(-d[d<0]@np.maximum(F[d<0,j],0)),3),
          "norm6",round(float(np.linalg.norm(C6[j])),3),"b6",round(float(Z["conv6_b"][j]),3),
          "att",round(float(Z["attn_q"][j]),3))
print("Most selective dog rows")
for i in np.where(d>0.25)[0]:
    nn=np.argsort(K[i])[::-1][1:5]
    jj=np.argsort(F[i])[::-1][:8]
    print(int(i),"d",round(float(d[i]),3),"similar",nn.tolist(),np.round(K[i,nn],2).tolist(),
          "topfeat",jj.tolist(),np.round(F[i,jj],2).tolist())
