# WHY: Evaluate algebraic weight reconstruction by withholding intact-row candidates, using only stored weight tensors as targets.
import numpy as np
from scipy.fft import dct
z=np.load('/work/source.npz'); f=np.load('/work/features.npz')
A=z['W1']; b=z['b1']; bad=np.array([4,7,8]); good=np.setdiff1d(np.arange(12),bad)
Y0=dct(A.reshape(12,2,48),norm='ortho',axis=-1)
targets={'mean':Y0[:,:,0], 'slope':Y0[:,:,1], 'low4':Y0[:,:,:4].reshape(12,-1), 'all':A, 'bias':b[:,None]}
results={k:[] for k in targets}; configs=[]; kernels=[]
for name in f.files:
    F=f[name]
    for colcenter in [False,True]:
        F1=F-F.mean(axis=0) if colcenter else F.copy()
        for normalize in [0,.5,1]:
            Fn=F1/np.maximum(np.linalg.norm(F1,axis=1,keepdims=True),1e-12)**normalize
            K=Fn@Fn.T
            K/=np.trace(K)/12
            for power in [.5,1,2]:
                s,u=np.linalg.eigh(K)
                K1=(u*np.maximum(s,1e-10)**power)@u.T
                K1/=np.trace(K1)/12
                for ridge in [.003,.01,.03,.1,.3,1,3,10]:
                    Kg=K1[np.ix_(good,good)]
                    # Intercept is represented by a constant kernel; all calculations are between tensors.
                    KK=K1+1
                    loo=np.zeros((len(good),12))
                    for j,idx in enumerate(good):
                        train=good[good!=idx]
                        loo[j,train]=np.linalg.solve(KK[np.ix_(train,train)]+ridge*np.eye(len(train)),KK[train,idx])
                    conf=(name,colcenter,normalize,power,ridge)
                    for key,Y in targets.items():
                        pred=loo@Y
                        score=np.mean((pred-Y[good])**2)
                        results[key].append((score,conf))
                    configs.append(conf); kernels.append(KK)
for key,res in results.items():
    res.sort(key=lambda q:q[0])
    base=np.mean((targets[key][good]-targets[key][good].mean(axis=0))**2)
    print('\nTARGET',key,'baseline variance',base)
    for r in res[:12]: print(r)
np.savez('/work/interpolation_cv.npz',good=good,bad=bad,
         results=np.array(results,dtype=object),configs=np.array(configs,dtype=object),
         kernels=np.array(kernels))
