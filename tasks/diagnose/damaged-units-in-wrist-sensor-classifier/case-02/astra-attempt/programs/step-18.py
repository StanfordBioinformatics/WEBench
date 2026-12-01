# WHY: Build nonlinear parameter descriptors and compare their ability to reconstruct withheld weight rows.
import numpy as np
from scipy.fft import dct
z=np.load('/work/source.npz'); B=z['W2']; C=z['W3']; D=z['W4']; Dc=D-D.mean(axis=0)
A=z['W1']; good=np.array([0,1,2,3,5,6,9,10,11])
Y=dct(A.reshape(12,2,48),norm='ortho',axis=-1)
targets={'mean':Y[:,:,0], 'slope':Y[:,:,1], 'quad':Y[:,:,2],
         'low4':Y[:,:,:4].reshape(12,-1), 'all':A, 'bias':z['b1'][:,None]}
bf={'pos':np.maximum(B,0),'neg':np.minimum(B,0),'abs':abs(B),'square':B**2,
    'signedsquare':B*abs(B),'cube':B**3}
cf={'C':C,'DC':Dc@C,'Cnorm':C/np.linalg.norm(C,axis=1,keepdims=True),
    'DCnorm':Dc@(C/np.linalg.norm(C,axis=1,keepdims=True))}
features={}
for bn,M in bf.items():
    features['B_'+bn]=M.T
    for cn,N in cf.items(): features[cn+'_B_'+bn]=(N@M).T
res={k:[] for k in targets}
for name,F in features.items():
    for center in [False,True]:
        F1=F-F.mean(axis=0) if center else F
        for normalize in [0,1]:
            Fn=F1/np.maximum(np.linalg.norm(F1,axis=1,keepdims=True),1e-12)**normalize
            K=Fn@Fn.T; K/=np.trace(K)/12
            for power in [.5,1,2]:
                s,u=np.linalg.eigh(K)
                K1=(u*np.maximum(s,1e-10)**power)@u.T; K1/=np.trace(K1)/12
                KK=K1+1
                for ridge in [.01,.03,.1,.3,1,3,10]:
                    loo=np.zeros((len(good),12))
                    for j,idx in enumerate(good):
                        tr=good[good!=idx]
                        loo[j,tr]=np.linalg.solve(KK[np.ix_(tr,tr)]+ridge*np.eye(len(tr)),KK[tr,idx])
                    for key,T in targets.items():
                        score=np.mean((loo@T-T[good])**2)
                        res[key].append((float(score),(name,center,normalize,power,ridge)))
for key in targets:
    res[key].sort(key=lambda r:r[0])
    print('\n',key)
    for r in res[key][:8]:print(r)
np.savez('/work/nonlinear_features.npz',**features)
np.savez('/work/nonlinear_cv.npz',results=np.array(res,dtype=object))
