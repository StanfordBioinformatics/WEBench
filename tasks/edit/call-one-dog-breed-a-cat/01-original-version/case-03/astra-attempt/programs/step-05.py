# WHY: Analyze parameter-derived feature correlations and related head directions.
import numpy as np
S=np.load("/work/source_weights.npz")
A=S["fc1_w"]; b=S["fc1_b"]; d=S["fc2_w"][1]-S["fc2_w"][0]
F=S["conv6_w"].reshape(128,-1)
dog=np.flatnonzero(d>.1); cat=np.flatnonzero(d<-.1)
for name,K in [
    ("filter_gram", F@F.T),
    ("spatial_sum_gram", S["conv6_w"].sum(axis=(2,3))@S["conv6_w"].sum(axis=(2,3)).T),
    ("positive_filter_gram", np.maximum(F,0)@np.maximum(F,0).T)]:
    G=A@K@A.T
    norms=np.sqrt(np.maximum(np.diag(G),1e-20))
    C=G/np.outer(norms,norms)
    print("\n",name,"neighbors of row52")
    print([(int(j),round(C[52,j],3),round(d[j],3)) for j in np.argsort(-C[52])[:20]])
    pd=np.average(A[dog],axis=0,weights=d[dog])
    pc=np.average(A[cat],axis=0,weights=-d[cat])
    cd=A@K@pd/(norms*np.sqrt(pd@K@pd))
    cc=A@K@pc/(norms*np.sqrt(pc@K@pc))
    score=(cc-cd)*d
    print("cat-relative ranking",
          [(int(i),*np.round([score[i],cc[i],cd[i]],3)) for i in dog[np.argsort(-score[dog])[:12]]])
for i in [24,52,9,18,64]:
    print("row",i,"d",d[i],"bias",b[i])
    print("positive",[(int(j),round(A[i,j],3)) for j in np.argsort(-A[i])[:16]])
    print("negative",[(int(j),round(A[i,j],3)) for j in np.argsort(A[i])[:12]])
for i in [8,125,87,108,122]:
    print("possible recipient",i,"d",d[i],"positive weight sum",np.maximum(A[i],0).sum(),
          "bias",b[i], "max weight", A[i].max())
