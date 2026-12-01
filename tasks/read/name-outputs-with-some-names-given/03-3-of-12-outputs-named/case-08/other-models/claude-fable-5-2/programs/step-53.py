# WHY: weights-only robustness check: least squares between weight tensors - express each uncertain unit's centred fc2 row (and fc2@fc1 row) as a combination of the confidently identified units' rows (Birman 0, Ragdoll 3, Siamese 4, GSP 5, Staffordshire 6, Leonberger 8, Mau 10) and inspect the partial coefficients. No network is run and no EXECUTE data are used.
import numpy as np
np.set_printoptions(linewidth=200, precision=3, suppress=True)
fc2 = np.asarray(W['fc2_w']).astype(np.float64)
fc1 = np.asarray(W['fc1_w']).astype(np.float64)
ref = [0, 3, 4, 5, 6, 8, 10]
rn = ['Birman', 'Ragdoll', 'Siamese', 'GSP', 'Staffie', 'Leonb', 'Mau']
for label, A in (('centred fc2 rows', fc2 - fc2.mean(0, keepdims=True)), ('centred fc2@fc1 rows', (fc2 @ fc1) - (fc2 @ fc1).mean(0, keepdims=True))):
    An = A / np.linalg.norm(A, axis=1, keepdims=True)
    B = An[ref].T                      # 128 x 7
    print(label)
    print('        ' + ' '.join('%8s' % n for n in rn) + '      R2')
    for u in (1, 2, 7, 9, 11):
        coef, res, rk, sv = np.linalg.lstsq(B, An[u], rcond=None)
        pred = B @ coef
        r2 = 1 - np.sum((An[u] - pred) ** 2) / np.sum(An[u] ** 2)
        print('   u%-3d ' % u + ' '.join('%8.3f' % c for c in coef) + '   %6.3f' % r2)
    # long-haired (Birman, Ragdoll, Leonberger) minus sleek (Siamese, GSP, Staffie, Mau) contrast direction
    d = An[[0, 3, 8]].mean(0) - An[[4, 5, 6, 10]].mean(0)
    d /= np.linalg.norm(d)
    print('   projection on (Birman,Ragdoll,Leonb) - (Siamese,GSP,Staffie,Mau) direction:',
          {('u%d' % u): round(float(An[u] @ d), 3) for u in (1, 2, 7, 9, 11)},
          ' refs:', {n: round(float(An[r] @ d), 3) for n, r in zip(rn, ref)})
    print()
