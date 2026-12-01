# WHY: Compare edits on breed-supporting versus breed-opposing output features, using weights only.
import numpy as np
A=np.asarray(W["fc2_w"]); F=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
C=[14,11,2,13,1,3,17,16,12,19]
for j,c in enumerate(C):
    D=np.asarray(W[f"edit{j}_dw"]); d=D[c]
    v=A[c]-A.mean(axis=0)
    masks={"positive":A[c]>0, "relative_positive":v>0,
           "top_class":np.argmax(A,axis=0)==c,
           "nonnegative_fc1mean":F.mean(axis=1)>0}
    print("\nedit",j,"class",c)
    for name,m in masks.items():
        print(name,"n",sum(m),"norm",round(np.linalg.norm(d[m]),4),
              "sum",round(d[m].sum(),4),"dot",round(d[m]@v[m],4),
              "posfrac",round(np.mean(d[m]>0),3) if sum(m) else None)
    print("dot positive target",round(d@np.maximum(A[c],0),5),
          "dot negative target",round(d@np.minimum(A[c],0),5))
    inds=np.argsort(A[c])[::-1][:16]
    print("most supporting features",inds.tolist())
    print("base",np.round(A[c,inds],4))
    print("edit",np.round(d[inds],4))
    print("coefficient absolute quantiles",np.round(np.quantile(abs(d),[0,.25,.5,.75,.9,.95,1]),5))
    print("other edited rows:")
    for r in np.where(np.linalg.norm(D,axis=1)>0)[0]:
        if r==c: continue
        print("row",r,"dot target positive",round(D[r]@np.maximum(A[c],0),5),
              "relative supporting sum",round(D[r,v>0].sum(),5),
              "most supporting coeff",np.round(D[r,inds],4))
