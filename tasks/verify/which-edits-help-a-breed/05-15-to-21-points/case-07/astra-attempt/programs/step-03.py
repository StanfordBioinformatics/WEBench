# WHY: Compare edit directions with head weights and detect provably inactive ReLU units using weight signs only.
import numpy as np
A=W["fc2_w"]; F=W["fc1_w"]; q=W["fc1_b"]
classes=[3,9,19,8,13,14,17,12,15,1]
E=np.stack([W[f"edit{j}_dw"][c] for j,c in enumerate(classes)])
dead=(np.max(F,axis=1)<=0)&(q<=0)
print("globally dead:",np.flatnonzero(dead))
print("fc1 row norms range:",np.min(np.linalg.norm(F,axis=1)),np.max(np.linalg.norm(F,axis=1)))
print("fc1 biases:",np.round(q,4))
print("fc1 singular values:",np.round(np.linalg.svd(F,compute_uv=False),4))
print("Columns sorted by total target edit magnitude:")
for k in np.argsort(np.linalg.norm(E,axis=0))[::-1][:40]:
    print(k,"E",np.round(E[:,k],3),"F norm/min/max/b",
          np.round([np.linalg.norm(F[k]),F[k].min(),F[k].max(),q[k]],4),
          "A norm",round(np.linalg.norm(A[:,k]),4))
for j,c in enumerate(classes):
    D=W[f"edit{j}_dw"]
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        v=D[r]
        corr=A@v/(np.linalg.norm(A,axis=1)*np.linalg.norm(v))
        print("edit",j,"row",r,"cos target",corr[c],
              "closest",[(int(k),round(float(corr[k]),4)) for k in np.argsort(np.abs(corr))[-4:][::-1]],
              "dot fc1_b",v@q,"norm vF",np.linalg.norm(v@F))
print("target-edit cosine matrix")
print(np.round(E@E.T/np.outer(np.linalg.norm(E,axis=1),np.linalg.norm(E,axis=1)),3))
