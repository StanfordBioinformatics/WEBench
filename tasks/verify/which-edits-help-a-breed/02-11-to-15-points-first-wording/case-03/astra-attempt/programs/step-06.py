# WHY: Identify coherent changes on each breed's strongest original output-weight coordinates.
import numpy as np
F=np.asarray(W["fc2_w"])
cs=[17,13,2,7,18,4,0,12,14,8]
for j,c in enumerate(cs):
    E=np.asarray(W[f"edit{j}_dw"])
    ix=np.argsort(F[c])[::-1]
    top=ix[:12]
    coherent=ix[(abs(E[c,ix])>.005)&(F[c,ix]>.075)]
    print("\nedit",j,"breed",c)
    print("top12: (coordinate, original weight, delta)")
    print([(int(k),round(float(F[c,k]),5),round(float(E[c,k]),5)) for k in top])
    print("strong-weight changed signs:",np.sign(E[c,coherent]).astype(int).tolist())
    print("strong-weight changed coordinates:",coherent.tolist())
    rows=np.flatnonzero(np.linalg.norm(E,axis=1)>0)
    if len(rows)==2:
        r=next(r for r in rows if r!=c)
        opposite=np.flatnonzero((np.abs(E[c]+E[r])<1e-12)&(abs(E[c])>.005))
        print("exact opposite coordinates:",opposite.tolist())
        print("target deltas there:",np.round(E[c,opposite],5))
    scores=[]
    for n in [5,7,10,12,16,20]:
        scores.append(float(np.mean(E[c,ix[:n]])))
    print("mean deltas on top [5,7,10,12,16,20]:",np.round(scores,6))
