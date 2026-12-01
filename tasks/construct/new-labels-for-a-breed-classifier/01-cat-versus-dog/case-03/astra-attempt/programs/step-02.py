# WHY: Analyze only head tensors and fc1 parameter geometry to design the binary layer.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
S = np.load('/work/source_weights.npz')
A, b = S['fc2_w'], S['fc2_b']
F, f = S['fc1_w'], S['fc1_b']
Ac = A - A.mean(0)
v = A[:6].mean(0) - A[6:].mean(0)
beta = b[:6].mean() - b[6:].mean()
names = ['Abyssinian','Birman','Bombay','British Shorthair','Egyptian Mau','Ragdoll',
         'American Bulldog','Pit Bull','Beagle','Cocker Spaniel','English Setter',
         'German Pointer','Havanese','Japanese Chin','Keeshond','Leonberger',
         'Miniature Pinscher','Newfoundland','Pug','Samoyed']
print('class row: bias, norm, centered norm, dot with group-mean contrast')
for i,n in enumerate(names):
    print(i, n, b[i], np.linalg.norm(A[i]), np.linalg.norm(Ac[i]), Ac[i]@v)
print('contrast norm and bias:', np.linalg.norm(v), beta)
print('mean bias cat/dog:', b[:6].mean(), b[6:].mean())
print('centered row cosine matrix:')
C = Ac @ Ac.T
C /= np.sqrt(np.outer(np.diag(C), np.diag(C)))
print(C)
print('centered head singular values:', np.linalg.svd(Ac, compute_uv=False))
print('mean head row norm', np.linalg.norm(A.mean(0)))
print('head sums over hidden dimensions:', A.sum(1))
print('fc1 row norms:', np.linalg.norm(F,axis=1))
print('head column norms:', np.linalg.norm(Ac,axis=0))
print('hidden contrast coordinates:', v)
print('fc1 row norm / head column norm correlation:', np.corrcoef(np.linalg.norm(F,axis=1),np.linalg.norm(Ac,axis=0))[0,1])
