# WHY: Analyze likely unchanged parameter groups and robust weight-to-weight reconstruction residuals.
import numpy as np
from scipy.fft import dct
from itertools import combinations
import shutil
S=np.load('/work/source.npz')
np.set_printoptions(precision=6,suppress=True,linewidth=200)
print('compilers', {k:shutil.which(k) for k in ['gcc','g++']})
for j in [107,164]:
    print('W2 row',j,S['W2'][j],'b2',S['b2'][j])
    q=(S['W2'][j]*np.sqrt(12)/2+.5)*2**24
    print('approx recovered low24',q)
    print('distance from integer',q-np.round(q))
A=S['W1']; T=(S['W4']-S['W4'].mean(0))@S['W3']@S['W2']
u,sv,vt=np.linalg.svd(T,full_matrices=False)
F=np.concatenate([dct(A[:,:48],norm='ortho'),dct(A[:,48:],norm='ortho')],1)
for cols in [[0,48],[0,1,2,48,49,50],[0,1,2,3,4,5,48,49,50,51]]:
    Y=F[:,cols]
    for rank in [1,2,3,4]:
        X=np.column_stack([np.ones(12),vt[:rank].T])
        scores=[]
        for bad in combinations(range(12),3):
            good=np.array([i for i in range(12) if i not in bad])
            Xg=X[good]; Yg=Y[good]
            hat=Xg@np.linalg.pinv(Xg)
            e=(Yg-hat@Yg)/(1-np.diag(hat))[:,None]
            scores.append((np.mean(e**2),bad))
        scores.sort()
        print('DCT',cols,'rank',rank,'top subsets',scores[:6])
