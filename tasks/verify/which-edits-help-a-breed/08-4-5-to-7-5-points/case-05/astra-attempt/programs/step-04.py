# WHY: Compare edits on the strongest class-associated output-weight coordinates, using weights only.
import numpy as np
F=np.asarray(W["fc2_w"]); Fc=F-F.mean(axis=0)
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
targets=[16,19,14,17,15,12,0,2,11,13]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"]); rows=np.flatnonzero(np.linalg.norm(D,axis=1)>1e-12)
    idx=np.argsort(Fc[c])[::-1][:20]
    print("\nEDIT",j,"breed",c,"changed rows",rows.tolist())
    print("coord  class-centered-weight  edits-in-row-order")
    for k in idx:
        print(int(k),round(Fc[c,k],5),np.round(D[rows,k],6).tolist())
    print("weighted sums over top 4/6/8/10/12/16/20/32 positive class coords, per changed row")
    order=np.argsort(Fc[c])[::-1]
    for n in [4,6,8,10,12,16,20,32]:
        ks=order[:n]
        print(n,np.round(D[rows][:,ks]@np.maximum(Fc[c,ks],0),6).tolist())
    print("top non-small positive class coords:")
    ks=np.flatnonzero((abs(D[c])>.006)&(Fc[c]>0))
    print([(int(k),round(Fc[c,k],4),round(D[c,k],5)) for k in ks])
