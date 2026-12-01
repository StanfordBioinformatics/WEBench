# WHY: Inspect supplied weights and candidate edit norms/spectra using weight-only computations.
import numpy as np
print(type(W))
print(list(W.keys()))
A=np.column_stack([W['fc1_w'],W['fc1_b']])
B=np.column_stack([W['fc2_w'],W['fc2_b']])
print('Source head norms',np.linalg.norm(A),np.linalg.norm(B))
print('Mislabel matrix\n',W['mislabel_matrix'])
for j in range(10):
    dA=W[f'cand{j}_U1']@W[f'cand{j}_V1'].T
    dB=W[f'cand{j}_U2']@W[f'cand{j}_V2'].T
    print(j,'dA,dB norms',np.linalg.norm(dA),np.linalg.norm(dB),
          'repaired norms',np.linalg.norm(A+dA),np.linalg.norm(B+dB))
    print('  dA singular',np.round(np.linalg.svd(dA,compute_uv=False)[:12],5))
    print('  dB singular',np.round(np.linalg.svd(dB,compute_uv=False),5))
np.savez('/work/weights_copy.npz',**{k:np.asarray(v) for k,v in W.items()})
