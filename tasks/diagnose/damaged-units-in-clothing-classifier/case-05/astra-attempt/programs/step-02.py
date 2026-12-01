# WHY: Analyze first-layer spatial patterns, smoothness, and initialization-scale background structure.
import numpy as np
from scipy.ndimage import gaussian_filter
a=np.load('/work/source_weights.npz'); A=a['W1'].reshape(12,28,28)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print('row mean/std, border mean/std, smooth/residual norms')
S=gaussian_filter(A,(0,1,1))
for j in range(12):
    border=np.r_[A[j,0],A[j,-1],A[j,1:-1,0],A[j,1:-1,-1]]
    print(j,A[j].mean(),A[j].std(),border.mean(),border.std(),np.linalg.norm(S[j]),np.linalg.norm(A[j]-S[j]))
print('corner weights for all rows\n', A[:,:2,:5].reshape(12,-1))
print('corner differences row0 vs pixels\n', (A[:,:2,:5]-A[:,:1,:1]).reshape(12,-1))
chars='@%#*+=-:.'
print('Smoothed filters: @ negative, = zero, . positive (fixed clip +/- .16)')
for j in range(12):
    print('\nUNIT',j)
    q=np.clip(np.rint((S[j]+.16)/.32*8),0,8).astype(int)
    for row in q[::2]:
        print(''.join(chars[i] for i in row))
print('smoothed Gram cosines\n', S.reshape(12,-1)@S.reshape(12,-1).T/np.outer(np.linalg.norm(S.reshape(12,-1),axis=1),np.linalg.norm(S.reshape(12,-1),axis=1)))
