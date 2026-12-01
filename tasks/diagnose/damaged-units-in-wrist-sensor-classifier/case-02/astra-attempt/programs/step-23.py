# WHY: Confirm localization from initialization residuals and test reconstruction of weight updates using downstream weight updates.
import numpy as np
from scipy.fft import dct
z=np.load('/work/source.npz'); q=np.load('/work/initial.npz')
B=z['W2']; C=z['W3']; D=z['W4']; dB=B-q['W2']; dC=C-q['W3']; dD=D-q['W4']
Dc=D-D.mean(axis=0); dDc=dD-dD.mean(axis=0)
bad=np.array([4,6,7]); good=np.setdiff1d(np.arange(12),bad)
A=z['W1']; dA=A-q['W1']
Y=dct(dA.reshape(12,2,48),norm='ortho',axis=-1)
print('healthy delta low DCTs',np.round(Y[good,:,:4],3))
features={}
for bn,M in [('B',B),('dB',dB)]:
    for cn,N in [('I',np.eye(256)),('C',C),('dC',dC),('DC',Dc@C),('dDC',dDc@C),
                 ('DdC',Dc@dC),('dDdC',dDc@dC)]:
        features[cn+'_'+bn]=(N@M).T
features['dB_b2aug']=np.column_stack([dB.T,(dB.T@(z['b2']-q['b2']))[:,None]])
targets={'mean':Y[:,:,0],'slope':Y[:,:,1],'low4':Y[:,:,:4].reshape(12,-1),'all':dA,'bias':(z['b1']-q['b1'])[:,None]}
res={k:[] for k in targets}
for name,F in features.items():
    for center in [False,True]:
        F1=F-F.mean(axis=0) if center else F
        for normalize in [0,.5,1]:
            Fn=F1/np.maximum(np.linalg.norm(F1,axis=1,keepdims=True),1e-12)**normalize
            K=Fn@Fn.T; K/=np.trace(K)/12
            for power in [.5,1,2]:
                s,u=np.linalg.eigh(K); K1=(u*np.maximum(s,1e-10)**power)@u.T
                K1/=np.trace(K1)/12; KK=K1+1
                for ridge in [.003,.01,.03,.1,.3,1,3,10]:
                    loo=np.zeros((len(good),12))
                    for j,idx in enumerate(good):
                        tr=good[good!=idx]
                        loo[j,tr]=np.linalg.solve(KK[np.ix_(tr,tr)]+ridge*np.eye(len(tr)),KK[tr,idx])
                    for key,T in targets.items():
                        score=np.mean((loo@T-T[good])**2)
                        res[key].append((float(score),(name,center,normalize,power,ridge)))
for key,T in targets.items():
    res[key].sort(key=lambda r:r[0])
    print('\n',key,'baseline variance',np.var(T[good],axis=0).mean())
    for r in res[key][:8]:print(r)
np.savez('/work/update_features.npz',**features)
np.savez('/work/update_cv.npz',results=np.array(res,dtype=object),good=good,bad=bad)
