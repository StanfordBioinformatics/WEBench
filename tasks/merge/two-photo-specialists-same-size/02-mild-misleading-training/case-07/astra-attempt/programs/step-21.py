# WHY: Summarize returned diagnostics and validate file identity, shapes, dtypes, and finiteness; no weight changes.
import numpy as np,json,hashlib
S=np.load('/work/pass_1.npz')
C=np.load('/work/pass_3.npz')
M=json.load(open('/work/crosslayer_merge_design.json'))
for t,p in enumerate(['A','B']):
    a=S[p+'__outputs'];b=C['crosslayer_merge__outputs'][:,8*t:8*(t+1)]
    err=(b-b.mean(1,keepdims=True))-(a-a.mean(1,keepdims=True))
    keep=np.array(M[p]['conv6_keep'])
    print(p,'probe prediction agreement',int((a.argmax(1)==b.argmax(1)).sum()),'of',len(a))
    print('centered logit RMSE',float(np.sqrt(np.mean(err**2))))
    print('per-probe centered logit RMSE',np.round(np.sqrt(np.mean(err**2,axis=1)),5))
    print('retained pooled-feature maximum difference',
          float(np.max(np.abs(C['crosslayer_merge__pooled'][:,64*t:64*(t+1)]-S[p+'__pooled'][:,keep]))))
    print('fc1 retained/linear/omitted',len(M[p]['fc1_keep']),len(M[p]['fc1_linear']),len(M[p]['fc1_zero']))
A=np.load('/work/answer.npz');F=np.load('/work/crosslayer_merge.npz')
assert set(A.files)==set(F.files)
assert all(np.array_equal(A[k],F[k]) for k in A.files)
assert all(A[k].dtype==np.float64 and np.isfinite(A[k]).all() and np.abs(A[k]).max()<=1e6 for k in A.files)
print('answer exactly matches cross-layer candidate; all entries finite float64.')
print('sha256',hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
