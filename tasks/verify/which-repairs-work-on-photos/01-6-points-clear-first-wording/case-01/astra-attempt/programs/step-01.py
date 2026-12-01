# WHY: Inspect supplied weights and candidate edit geometry using weight-only computations.
import numpy as np
print(type(W))
print(list(W.keys()))
A=np.column_stack([W['fc1_w'], W['fc1_b']])
B=np.column_stack([W['fc2_w'], W['fc2_b']])
print("source norms", np.linalg.norm(A), np.linalg.norm(B))
for i in range(10):
    D1=W[f'cand{i}_U1']@W[f'cand{i}_V1'].T
    D2=W[f'cand{i}_U2']@W[f'cand{i}_V2'].T
    print(i, "delta norms", np.linalg.norm(D1),np.linalg.norm(D2),
          "repaired norms",np.linalg.norm(A+D1),np.linalg.norm(B+D2),
          "bias norms",np.linalg.norm((A+D1)[:,-1]),np.linalg.norm((B+D2)[:,-1]))
    print("  singular1",np.round(np.linalg.svd(D1,compute_uv=False)[:12],4))
    print("  singular2",np.round(np.linalg.svd(D2,compute_uv=False),4))
np.savez("/work/heads.npz", A=A, B=B,
         D1=np.array([W[f'cand{i}_U1']@W[f'cand{i}_V1'].T for i in range(10)]),
         D2=np.array([W[f'cand{i}_U2']@W[f'cand{i}_V2'].T for i in range(10)]))
