# WHY: weights-only check: cosines between difference vectors of fc2 rows (and fc2@fc1 rows). Tests whether (unit9 - unit11) and (unit1 - unit7), (unit2 - unit7) align with known 'long-haired/cobby minus sleek' differences (Birman-Siamese, Ragdoll-Siamese, Leonberger-Staffordshire, Leonberger-GSP). No network is run.
import numpy as np
np.set_printoptions(linewidth=200, precision=3, suppress=True)
fc2 = np.asarray(W['fc2_w']).astype(np.float64)
fc1 = np.asarray(W['fc1_w']).astype(np.float64)
def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
for label, A in (('fc2 rows', fc2), ('fc2@fc1 rows', fc2 @ fc1)):
    refs = {'Birman-Siamese': A[0] - A[4], 'Ragdoll-Siamese': A[3] - A[4], 'Leonb-Staffie': A[8] - A[6], 'Leonb-GSP': A[8] - A[5]}
    tests = {'u9-u11': A[9] - A[11], 'u1-u7': A[1] - A[7], 'u2-u7': A[2] - A[7], 'u1-u2': A[1] - A[2]}
    print(label)
    print('            ' + ' '.join('%16s' % k for k in refs))
    for tn, tv in tests.items():
        print('  %-8s  ' % tn + ' '.join('%16.3f' % cos(tv, rv) for rv in refs.values()))
    print('  reference self-consistency: cos(Birman-Siamese, Leonb-Staffie) = %.3f, cos(Ragdoll-Siamese, Leonb-GSP) = %.3f, cos(Birman-Siamese, Leonb-GSP) = %.3f'
          % (cos(refs['Birman-Siamese'], refs['Leonb-Staffie']), cos(refs['Ragdoll-Siamese'], refs['Leonb-GSP']), cos(refs['Birman-Siamese'], refs['Leonb-GSP'])))
    print('  cos(u9-u11, u1-u7) = %.3f   cos(u9-u11, u2-u7) = %.3f   cos(u9-u11, u1-u2) = %.3f' % (cos(tests['u9-u11'], tests['u1-u7']), cos(tests['u9-u11'], tests['u2-u7']), cos(tests['u9-u11'], tests['u1-u2'])))
    print()
