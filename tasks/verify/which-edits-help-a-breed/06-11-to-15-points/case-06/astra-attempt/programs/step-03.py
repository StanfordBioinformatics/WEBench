# WHY: Analyze head weights, edit directions, and globally inactive units using weights only.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
classes=[14,15,19,10,4,6,3,12,1,17]
print("fc1 singular values:",np.linalg.svd(A,compute_uv=False))
print("fc1 bias:",np.round(b,5))
print("fc1 row norms:",np.round(np.linalg.norm(A,axis=1),5))
dead=(np.max(A,axis=1)<=0)&(b<=0)
print("Provably inactive fc1 units from g>=0:",np.flatnonzero(dead))
print("fc1 positive weight count per row:",np.sum(A>0,axis=1))
for j,c in enumerate(classes):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        d=D[r]; k=np.argsort(abs(d))[-12:][::-1]
        print("row",r,"sum",d.sum(),"d.b",d@b,
              "norm(d.A)",np.linalg.norm(d@A),"d.A sum",(d@A).sum())
        print("largest entries (idx, delta, fc1bias, fc1norm, fc2target):")
        print(np.round(np.column_stack([k,d[k],b[k],np.linalg.norm(A,axis=1)[k],F[c,k]]),5))
        print("cosines to fc2 rows:",np.round(F@d/(np.linalg.norm(F,axis=1)*np.linalg.norm(d)),3))
