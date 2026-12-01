# WHY: Compare weight-only reconstruction kernels using leave-one-out prediction of intact incoming weights.
import numpy as np
from scipy.fft import dct
S=np.load('/work/source.npz'); I=np.load('/work/init.npz')
good=np.array([0,1,3,4,5,7,8,9,11]);bad=np.array([2,6,10])
A=S['W1']; dA=A-I['W1']; B=S['W2'];dB=B-I['W2']; C=S['W3'];dC=C-I['W3'];D=S['W4'];dD=D-I['W4']
D=D-D.mean(0);dD=dD-dD.mean(0)
F=np.concatenate([dct(dA[:,:48],norm='ortho'),dct(dA[:,48:],norm='ortho')],1)
np.set_printoptions(precision=4,suppress=True,linewidth=200)
features={
 'B':B,'dB':dB,'B0':I['W2'],
 'CB':C@B,'CdB':C@dB,'dCB':dC@B,'dCdB':dC@dB,
 'DCB':D@C@B,'DCdB':D@C@dB,'DdCB':D@dC@B,'DdCdB':D@dC@dB,
 'dDCB':dD@C@B,'dDCdB':dD@C@dB,
 'Bpos':np.maximum(B,0),'dBpos':np.maximum(dB,0),
 'A0':I['W1'].T,
}
target=np.column_stack([dA,S['b1']-I['b1']])
# Scalar reference losses for the two DCT DC terms, all coefficients, and bias.
def losses(pred, truth):
    e=pred-truth
    return np.array([np.mean(e[:,:48].sum(1)**2+e[:,48:96].sum(1)**2)/48/2,
                     np.mean(np.sum(e[:,:96]**2,1)),np.mean(e[:,96]**2)])
records=[]
for name,X in features.items():
    K=X.T@X;K=K/(np.trace(K)/12)
    for intercept in [False,True]:
        for alpha in np.logspace(-4,2,19):
            preds=[]
            for j in good:
                g=good[good!=j]
                Kg=K[np.ix_(g,g)]+alpha*np.eye(len(g))
                if intercept:
                    mat=np.block([[Kg,np.ones((len(g),1))],[np.ones((1,len(g))),np.zeros((1,1))]])
                    coef=np.linalg.solve(mat,np.vstack([target[g],np.zeros((1,97))]))
                    pred=np.r_[K[j,g],1]@coef
                else:
                    pred=K[j,g]@np.linalg.solve(Kg,target[g])
                preds.append(pred)
            score=losses(np.array(preds),target[good])
            records.append((name,intercept,float(alpha),*score))
print('best DC reconstructions')
for r in sorted(records,key=lambda r:r[3])[:25]:print(r)
print('best full-row reconstructions')
for r in sorted(records,key=lambda r:r[4])[:25]:print(r)
np.savez('/work/reconstruction_features.npz',**features)
np.save('/work/reconstruction_records.npy',np.array(records,dtype=object),allow_pickle=True)
print('incoming update Gram correlations on intact pairs')
tri=np.triu_indices(len(good),1)
for name,X in features.items():
    G=X[:,good].T@X[:,good]
    for label,Y in [('full',dA[good]),('DC',F[good][:,[0,48]])]:
        H=Y@Y.T
        print(name,label,np.corrcoef(G[tri],H[tri])[0,1])
