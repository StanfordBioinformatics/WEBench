# WHY: Search initialization fingerprints and inspect low-rank cross-layer weight alignment, without network evaluations.
import numpy as np
from scipy.fft import dct
S=np.load('/work/source.npz')
A=S['W1']; B=S['W2']; C=S['W3']; D=S['W4']
np.set_printoptions(precision=4,suppress=True,linewidth=200)
T=(D-D.mean(0))@C@B
u,s,vt=np.linalg.svd(T,full_matrices=False)
print('template singular values',s)
F=np.concatenate([dct(A[:,:48],norm='ortho'),dct(A[:,48:],norm='ortho')],1)
print('unit; template coordinates; HR,ST DC\n',np.column_stack([np.arange(12),vt[:5].T*s[:5],F[:,0],F[:,48]]))
print('correlations template coords vs W1 DCT coords\n',np.corrcoef(np.concatenate([vt[:5],F[:,[0,1,2,3,4,5,48,49,50]].T],0))[:5,5:])

# PyTorch CPU float32 uniform draws use the low 24 bits of MT19937 draws.
# Test a broad, fixed seed range using only supplied weight matrices as evidence.
n=12*96+12+256*12
target=B.ravel()
best=[]
for seed in range(20000):
    rng=np.random.RandomState(seed)
    z=rng.randint(0,2**32,size=n,dtype=np.uint32)
    q=((z[1164:] & np.uint32(0xffffff)).astype(np.float64)/2**24-.5)*2/np.sqrt(12)
    score=np.dot(q,target)/(np.linalg.norm(q)*np.linalg.norm(target))
    best.append((score,seed))
best.sort(reverse=True)
print('top initialization correlations (score,seed)',best[:12])
np.save('/work/seed_search.npy',np.array(best))
if best[0][0]>.3:
    seed=best[0][1]
    rng=np.random.RandomState(seed)
    z=rng.randint(0,2**32,size=80564,dtype=np.uint32)
    z=(z & np.uint32(0xffffff)).astype(np.float64)/2**24
    init={}; off=0
    for wn,bn,fan in [('W1','b1',96),('W2','b2',12),('W3','b3',256),('W4','b4',256)]:
        for k in [wn,bn]:
            v=S[k]; cnt=v.size
            init[k]=((z[off:off+cnt]-.5)*2/np.sqrt(fan)).reshape(v.shape)
            off+=cnt
    np.savez('/work/init.npz',seed=np.array(seed),**init)
    for k in init:
        print(k,'initial-final correlation',np.corrcoef(init[k].ravel(),S[k].ravel())[0,1],
              'update norm',np.linalg.norm(S[k]-init[k]))
    print('W1 row initialization correlations',[np.corrcoef(A[j],init['W1'][j])[0,1] for j in range(12)])
    print('W1 high-frequency init correlations',[np.corrcoef(np.diff(A[j].reshape(2,48),axis=1).ravel(),np.diff(init['W1'][j].reshape(2,48),axis=1).ravel())[0,1] for j in range(12)])
