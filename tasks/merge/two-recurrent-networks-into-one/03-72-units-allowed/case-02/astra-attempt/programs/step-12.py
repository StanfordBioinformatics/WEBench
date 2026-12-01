# WHY: Summarize held-out EXECUTE measurements with per-sequence confidence
# intervals; the candidate weights remain unchanged.
import numpy as np
runs=[np.load(f'/work/pass_{i}.npz') for i in range(1,5)]
Y=np.concatenate([r['answer__outputs'] for r in runs])
print('validation sequences',len(Y),'steps',Y.shape[1],'finite',np.isfinite(Y).all())
for j,n in enumerate(['A','B']):
    y=np.concatenate([r[n+'__outputs'] for r in runs])
    yh=Y[:,:,4*j:4*j+4]
    for label,sl in [('E',slice(None)),('F',slice(192,256))]:
        a=y[:,sl]; b=yh[:,sl]; mean=a.mean(axis=(0,1))
        num=np.sum((b-a)**2,axis=(1,2))
        den=np.sum((a-mean)**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/(len(num)**.5*den.mean())
        upper=np.sqrt(max(0,ratio+1.959963984540054*se))
        print(f'{label}_{n}: estimate={np.sqrt(ratio):.9f}, 95%-upper={upper:.9f}, max_abs={np.max(np.abs(a-b)):.9f}')
a=np.load('/work/answer.npz')
print('schema',[(k,a[k].shape,str(a[k].dtype)) for k in a.files])
print('finite weights',all(np.isfinite(a[k]).all() for k in a.files))
