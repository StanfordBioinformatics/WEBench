# WHY: Inspect supplied weights and candidate edit geometry using weight-only computations.
import numpy as np
print(type(W), len(W))
print(list(W.keys()))
A=np.column_stack([W['fc1_w'], W['fc1_b']])
B=np.column_stack([W['fc2_w'], W['fc2_b']])
print("source norms",np.linalg.norm(A),np.linalg.norm(B))
D1=[]; D2=[]
for j in range(10):
    d1=W[f'cand{j}_U1']@W[f'cand{j}_V1'].T
    d2=W[f'cand{j}_U2']@W[f'cand{j}_V2'].T
    D1.append(d1);D2.append(d2)
    print(j, "edit norms",np.linalg.norm(d1),np.linalg.norm(d2),
          "head norms",np.linalg.norm(A+d1),np.linalg.norm(B+d2),
          "bias norms",np.linalg.norm((A+d1)[:,-1]),np.linalg.norm((B+d2)[:,-1]))
    print(" sv1",np.round(np.linalg.svd(d1,compute_uv=False)[:13],4))
    print(" sv2",np.round(np.linalg.svd(d2,compute_uv=False),4))
np.savez('/work/heads.npz',A=A,B=B,D1=np.array(D1),D2=np.array(D2))
print("pairwise delta1 distances")
print(np.round([[np.linalg.norm(x-y) for y in D1] for x in D1],3))
print("pairwise delta2 distances")
print(np.round([[np.linalg.norm(x-y) for y in D2] for x in D2],3))
