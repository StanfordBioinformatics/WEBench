# WHY: Test weight-only scalar quantization consistency; no behavioral objective or network evaluation is involved.
import numpy as np
z=np.load('/work/heads.npz'); B=z['B']; D2=z['D2']
R=D2[2]/.85
best_delta=[]; best_target=[]
for start in range(1000,20001,500):
    s=np.arange(start,min(start+500,20001),dtype=np.float64)/10000
    X=R[None,:,:]/s[:,None,None]
    e=np.sum((X-X.astype(np.float32).astype(np.float64))**2,axis=(1,2))
    Y=X+B
    f=np.sum((Y-Y.astype(np.float32).astype(np.float64))**2,axis=(1,2))
    for idx in np.argsort(e)[:3]: best_delta.append((float(np.sqrt(e[idx])),float(s[idx])))
    for idx in np.argsort(f)[:3]: best_target.append((float(np.sqrt(f[idx])),float(s[idx])))
print('best delta quantization',sorted(best_delta)[:12])
print('best target quantization',sorted(best_target)[:12])
print('source exact f32?',np.array_equal(B,B.astype(np.float32).astype(np.float64)))
