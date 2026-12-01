# WHY: Inspect the supplied arrays and summarize head edits using weight-only norms and singular values.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
A=np.c_[W['fc1_w'],W['fc1_b']]
B=np.c_[W['fc2_w'],W['fc2_b']]
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("source head norms",np.linalg.norm(A),np.linalg.norm(B))
print("source fc2 row norms",np.linalg.norm(B,axis=1))
print("source biases",A[:,-1],B[:,-1])
for j in range(10):
    D1=W[f'cand{j}_U1']@W[f'cand{j}_V1'].T
    D2=W[f'cand{j}_U2']@W[f'cand{j}_V2'].T
    print(j, "edit norms",np.linalg.norm(D1),np.linalg.norm(D2),
          "head norms",np.linalg.norm(A+D1),np.linalg.norm(B+D2))
    print("  s1",np.linalg.svd(D1,compute_uv=False)[:13])
    print("  s2",np.linalg.svd(D2,compute_uv=False))
    print("  b2",(B+D2)[:,-1])
Path('/work').mkdir(exist_ok=True)
np.savez('/work/weight_heads.npz',A=A,B=B,
         **{f'D{k}_{j}':W[f'cand{j}_U{k}']@W[f'cand{j}_V{k}'].T for j in range(10) for k in (1,2)})
