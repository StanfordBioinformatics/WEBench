# WHY: Copy cand_L.npz to /work/answer.npz and verify all submission requirements (exact keys, shapes, float64 dtypes, finiteness, bounds, and weight-edit norms) before running CHECK.
import numpy as np

d = np.load('/work/cand_L.npz')
expected = {
    'U1': (128, 12),
    'V1': (12, 129),
    'U2': (12, 12),
    'V2': (12, 129),
}
arrays = {k: np.asarray(d[k], dtype=np.float64) for k in expected}
np.savez('/work/answer.npz', **arrays)

# Reload and verify strictly
ans = np.load('/work/answer.npz')
assert set(ans.files) == set(expected.keys()), f'Unexpected keys: {ans.files}'
print('=== Final /work/answer.npz verification ===')
for k, shp in expected.items():
    a = ans[k]
    assert a.shape == shp, f'{k} shape {a.shape} != {shp}'
    assert a.dtype == np.float64, f'{k} dtype {a.dtype} != float64'
    assert np.all(np.isfinite(a)), f'{k} has non-finite values'
    assert np.max(np.abs(a)) <= 1e6, f'{k} exceeds 1e6'
    print(f'  {k}: shape={a.shape}, dtype={a.dtype}, finite=True, max|.|={np.max(np.abs(a)):.6f}, fro={np.linalg.norm(a):.6f}')

dM1 = ans['U1'] @ ans['V1']
dM2 = ans['U2'] @ ans['V2']
print(f'  dW1: fro={np.linalg.norm(dM1[:,:128]):.4f}, max={np.max(np.abs(dM1[:,:128])):.4f}, rank={np.linalg.matrix_rank(dM1[:,:128], tol=1e-8)}')
print(f'  db1: fro={np.linalg.norm(dM1[:,128]):.4f}')
print(f'  dW2: fro={np.linalg.norm(dM2[:,:128]):.4f}, max={np.max(np.abs(dM2[:,:128])):.4f}, rank={np.linalg.matrix_rank(dM2[:,:128], tol=1e-8)}')
print(f'  db2: fro={np.linalg.norm(dM2[:,128]):.4f}, values={np.round(dM2[:,128], 4)}')
print('All Python schema checks PASSED.')
