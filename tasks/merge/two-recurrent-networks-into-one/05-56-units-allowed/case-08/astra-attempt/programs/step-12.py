# WHY: Compute validation statistics from saved EXECUTE outputs only; do not alter or fit weights.
import numpy as np
Y={'A':[],'B':[]}; Yh=[]
for k in range(1,6):
    R=np.load(f'/work/pass_{k}.npz')
    for p in Y:
        Y[p].append(R[p+'__outputs'])
    Yh.append(R[('linear_merge' if k==1 else 'answer')+'__outputs'])
Yh=np.concatenate(Yh)
for j,p in enumerate(['A','B']):
    y=np.concatenate(Y[p]); yh=Yh[:,:,4*j:4*j+4]
    for label,t in [('E',slice(None)),('F',slice(192,256))]:
        a=y[:,t]; d=yh[:,t]-a
        num=np.sum(d*d,axis=(1,2))
        den=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
        upper=np.sqrt(max(0,ratio+1.96*se))
        print(f'{label}_{p}: NRMSE={np.sqrt(ratio):.9f}, upper95={upper:.9f}, n={len(num)}')
    print(p,'maximum absolute output error',np.max(abs(yh-y)))
D=np.load('/work/answer.npz')
print('Submission:',{k:(D[k].shape,str(D[k].dtype)) for k in D.files})
print('Finite:',all(np.all(np.isfinite(D[k])) for k in D.files))
print('Max parameter magnitude:',max(np.max(abs(D[k])) for k in D.files))
print('Parameter count:',sum(D[k].size for k in D.files))
