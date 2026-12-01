# WHY: Test the consistency of a weight-only verdict using positive class-feature alignments and exact two-row structure.
import numpy as np
F=W["fc2_w"]
cs=[1,12,19,16,3,6,7,14,5,13]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
for j,c in enumerate(cs):
    D=W[f"edit{j}_dw"]; d=D[c]
    print("\nEDIT",j,"target",c)
    for k in [8,12,16,24,32,48]:
        ids=np.argsort(F[c])[-k:]
        substantial=ids[np.abs(d[ids])>0.0045]
        print("top",k,"weighted alignment",d[ids]@F[c,ids],
              "substantial +/-",np.sum(d[substantial]>0),np.sum(d[substantial]<0))
    for threshold in [.06,.075,.09,.10]:
        ids=np.flatnonzero(F[c]>=threshold)
        print("threshold",threshold,"n",len(ids),"alignment",d[ids]@F[c,ids],
              "edit sum",d[ids].sum())
    changed=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    if len(changed)==2:
        r=int(changed[changed!=c][0])
        ids=np.flatnonzero((np.abs(d+D[r])<1e-12)&(np.abs(d)>0.0045))
        print("exact opposing component indices",ids)
        print("target component",d[ids])
        print("target weights",F[c,ids],"rival weights",F[r,ids])
        print("positive-class relative alignment",(d-D[r])@np.maximum(F[c],0))
scores=np.array([W[f"edit{j}_dw"][c]@np.maximum(F[c],0) for j,c in enumerate(cs)])
print("\nPositive class-weight alignment scores:",scores)
print("Inferred verdicts:",(scores>0).astype(int))
