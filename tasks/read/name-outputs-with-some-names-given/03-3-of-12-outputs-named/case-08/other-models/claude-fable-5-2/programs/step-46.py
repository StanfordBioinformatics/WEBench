# WHY: weights-only analysis of how the three orange-dog units (1,2,7) and the two grey-cat units (9,11) relate to the confidently identified units (Birman 0, Ragdoll 3, Siamese 4, GSP 5, Staffordshire 6, Leonberger 8, Mau 10) in fc2 weight space, raw and centred, plus matched long-haired-vs-short-haired contrasts. No network is run.
import numpy as np
np.set_printoptions(linewidth=200, precision=3, suppress=True)
fc2 = np.asarray(W['fc2_w']).astype(np.float64)
fc1 = np.asarray(W['fc1_w']).astype(np.float64)
def cosm(A):
    n = A / np.linalg.norm(A, axis=1, keepdims=True)
    return n @ n.T
Craw = cosm(fc2)
Ccen = cosm(fc2 - fc2.mean(0, keepdims=True))
# also similarity in pooled-feature (g) space through the linearised head M = fc2 @ fc1
M = fc2 @ fc1
Cm = cosm(M - M.mean(0, keepdims=True))
names = {0: 'Birman', 3: 'Ragdoll', 4: 'Siamese', 5: 'GSP', 6: 'Staffie', 8: 'Leonb', 10: 'Mau', 9: 'u9', 11: 'u11', 1: 'u1', 2: 'u2', 7: 'u7'}
ref = [0, 3, 4, 5, 6, 8, 10, 9, 11]
for label, C in (('raw fc2 cosine', Craw), ('centred fc2 cosine', Ccen), ('centred cosine of fc2@fc1', Cm)):
    print(label)
    print('        ' + ' '.join('%8s' % names[r] for r in ref))
    for u in (1, 2, 7, 9, 11):
        print('%6s  ' % names[u] + ' '.join('%8.3f' % C[u, r] for r in ref))
    # matched contrasts: long-haired minus short-haired counterparts
    for u in (1, 2, 7, 9, 11):
        c1 = C[u, 0] - C[u, 4]            # Birman - Siamese
        c2 = C[u, 3] - C[u, 4]            # Ragdoll - Siamese
        c3 = C[u, 8] - 0.5 * (C[u, 5] + C[u, 6])   # Leonberger - mean(GSP, Staffie)
        c4 = 0.5 * (C[u, 5] + C[u, 6])    # closeness to sleek white-patched dogs
        print('  %s: Birman-Siamese %+.3f  Ragdoll-Siamese %+.3f  Leonb-(GSP,Staffie) %+.3f  mean(GSP,Staffie) %+.3f' % (names[u], c1, c2, c3, c4))
    print()
print('fc2 row norms:', np.round(np.linalg.norm(fc2, axis=1), 3))
print('fc2@fc1 row norms:', np.round(np.linalg.norm(M, axis=1), 3))
