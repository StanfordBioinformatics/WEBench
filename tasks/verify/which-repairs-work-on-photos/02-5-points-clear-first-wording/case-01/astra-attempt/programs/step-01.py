# WHY: Inspect the supplied weight arrays and summarize candidate edit sizes and spectra.
import numpy as np
print(type(W))
print(list(W.keys()))
A = np.column_stack([W['fc1_w'], W['fc1_b']])
B = np.column_stack([W['fc2_w'], W['fc2_b']])
print('source head norms', np.linalg.norm(A), np.linalg.norm(B))
for j in range(10):
    dA = W[f'cand{j}_U1'] @ W[f'cand{j}_V1'].T
    dB = W[f'cand{j}_U2'] @ W[f'cand{j}_V2'].T
    print(j, 'delta norms', np.linalg.norm(dA), np.linalg.norm(dB),
          'head norms', np.linalg.norm(A+dA), np.linalg.norm(B+dB),
          's1', np.round(np.linalg.svd(dA, compute_uv=False)[:12],4),
          's2', np.round(np.linalg.svd(dB, compute_uv=False),4))
