# WHY: Analyze head weights, globally inactive units, and edit alignment without computing activations.
import numpy as np
A=np.asarray(W["fc2_w"]); B=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
targets=[8,17,3,9,19,0,13,11,12,15]
dead=(B.max(axis=1)<=0)&(b<=0)
print("Globally dead units:",np.where(dead)[0])
print("fc1 bias",np.round(b,4))
print("fc1 row norms",np.round(np.linalg.norm(B,axis=1),4))
print("fc1 row sums",np.round(B.sum(axis=1),4))
print("fc1 positive fractions",np.round((B>0).mean(axis=1),3))
print("fc2 column norms",np.round(np.linalg.norm(A,axis=0),4))
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j)
    for r in np.where(np.linalg.norm(D,axis=1)>1e-12)[0]:
        d=D[r]
        k=np.argsort(abs(d))[-12:][::-1]
        print("row",r,"sum",d.sum(),"dead norm",np.linalg.norm(d[dead]))
        print("top units",k,"values",np.round(d[k],4))
        print("dot fc2 rows",np.round(A@d,4))
        print("dot fc1 bias",d@b,"dot positive bias",d@np.maximum(b,0))
        print("composed fc1: min/max/sum/norm", (d@B).min(),(d@B).max(),(d@B).sum(),np.linalg.norm(d@B))
