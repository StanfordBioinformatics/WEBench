# WHY: Test initialization quantization and RNG conventions using parameter arrays only.
import numpy as np, importlib.util
S=np.load('/work/source.npz')
np.set_printoptions(precision=5,suppress=True,linewidth=200)
for k in ['W3','b3','W4','b4']:
    a=S[k]
    grid=(a*2**27 == np.round(a*2**27)) & (np.abs(a)<=.0625)
    print(k,'initial-grid fraction',grid.mean())
    if a.ndim==2:
        print('row grid fraction top',sorted(enumerate(grid.mean(1)), key=lambda t:-t[1])[:30])
        print('column grid fraction top',sorted(enumerate(grid.mean(0)), key=lambda t:-t[1])[:12])
print('modules', {k:importlib.util.find_spec(k) is not None for k in ['torch','z3']})
if importlib.util.find_spec('torch') is not None:
    import torch
    torch.manual_seed(0)
    t=torch.empty(20).uniform_(0,1).numpy()
    n=np.random.RandomState(0).randint(0,2**32,size=20,dtype=np.uint32)
    print('torch uniforms',t)
    print('MT low24', (n & 0xffffff).astype(float)/2**24)
    print('MT high24',(n >> 8).astype(float)/2**24)

# Independent robust fits of template SVD coordinates onto low-order incoming-weight coefficients.
from itertools import combinations
from scipy.fft import dct
A=S['W1']; T=(S['W4']-S['W4'].mean(0))@S['W3']@S['W2']
u,sv,vt=np.linalg.svd(T,full_matrices=False)
F=np.concatenate([dct(A[:,:48],norm='ortho'),dct(A[:,48:],norm='ortho')],1)
for rank in [1,2,3,4]:
    X=np.column_stack([np.ones(12),vt[:rank].T])
    Y=F[:,[0,48]]
    scores=[]
    for bad in combinations(range(12),3):
        good=np.array([i for i in range(12) if i not in bad])
        Xg=X[good]; Yg=Y[good]
        hat=Xg@np.linalg.pinv(Xg)
        e=(Yg-hat@Yg)/(1-np.diag(hat))[:,None]
        scores.append((np.mean(e**2),bad))
    scores.sort()
    print('rank',rank,'lowest leave-one-out DC weight residuals',scores[:12])
