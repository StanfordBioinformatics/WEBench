# WHY: inspect the supplied arrays (shapes, known_units, names_onehot) and compute weight-only similarity between the 12 output-unit rows of fc2_w (raw, centered, and through fc1) to see whether the 4 look-alike groups show up as clusters around the 3 named units.
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=200)
print(type(W))
try:
    keys = list(W.keys())
except Exception as e:
    keys = [k for k in dir(W) if not k.startswith('_')]
print(keys)
for k in keys:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, float(np.abs(a).mean()), float(a.min()), float(a.max()))
print('known_units', np.asarray(W['known_units']))
print('names_onehot argmax', np.asarray(W['names_onehot']).argmax(1))
fc2 = np.asarray(W['fc2_w']).astype(np.float64); b2 = np.asarray(W['fc2_b']).astype(np.float64)
print('fc2_b', b2)
print('row norms', np.linalg.norm(fc2, axis=1))
def cos(M):
    Mn = M / np.linalg.norm(M, axis=1, keepdims=True)
    return Mn @ Mn.T
print('cosine raw fc2 rows'); print(cos(fc2))
fc2c = fc2 - fc2.mean(0, keepdims=True)
C = cos(fc2c)
print('cosine centered fc2 rows'); print(C)
# for each unit list most similar units
for u in range(12):
    order = np.argsort(-C[u])
    print(u, [(int(v), round(float(C[u, v]), 2)) for v in order[1:6]])
# effective map through fc1 (ignoring relu) : similarity of fc2@fc1 rows
fc1 = np.asarray(W['fc1_w']).astype(np.float64)
E = fc2 @ fc1
Ec = E - E.mean(0, keepdims=True)
C2 = cos(Ec)
print('cosine centered (fc2@fc1) rows'); print(C2)
for u in range(12):
    order = np.argsort(-C2[u])
    print(u, [(int(v), round(float(C2[u, v]), 2)) for v in order[1:6]])
