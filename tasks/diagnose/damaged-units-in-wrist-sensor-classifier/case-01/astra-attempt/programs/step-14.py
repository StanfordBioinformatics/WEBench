# WHY: Estimate missing DC coefficients and biases solely from algebraic weight features, validated on intact weight entries.
import numpy as np
from scipy.fft import dct
from scipy.special import expit
z=np.load('/work/source.npz');ini=np.load('/work/init.npz')
good=np.load('/work/good.npy');bad=np.load('/work/bad.npy')
C=dct(z['W1'].reshape(12,2,48),axis=-1,norm='ortho')
C0=dct(ini['W1'].reshape(12,2,48),axis=-1,norm='ortho')
Y=np.c_[C[:,:,0],z['b1']]
B=z['W2'];B0=ini['W2'];D=B-B0
def soft(a,t):return np.sign(a)*np.maximum(np.abs(a)-t,0)
V4s={'final':z['W4'],'delta':z['W4']-ini['W4'],
     'positive':np.maximum(z['W4'],0),'soft':soft(z['W4'],.06)}
V3s={'final':z['W3'],'delta':z['W3']-ini['W3'],
     'positive':np.maximum(z['W3'],0),'negative':np.minimum(z['W3'],0),
     'soft':soft(z['W3'],.07)}
features={}
for n4,V4 in V4s.items():
    V4=V4-V4.mean(axis=0)
    for n3,V3 in V3s.items():
        for n2,V2 in [('final',B),('delta',D)]:
            features[n4+'/'+n3+'/'+n2]=(V4@V3@V2).T
features['B']=B.T;features['dB']=D.T
features['W3B']=(z['W3']@B).T
db=z['b2']-ini['b2']
stats=np.c_[B.T@z['b2'],D.T@db,
            B.mean(axis=0),D.mean(axis=0),np.linalg.norm(B,axis=0),
            np.linalg.norm(D,axis=0),np.mean(np.sign(D)*np.sign(db[:,None]),axis=0),
            np.linalg.norm(np.maximum(B,0),axis=0),np.linalg.norm(np.minimum(B,0),axis=0)]
features['stats']=(stats-stats.mean(axis=0))/stats.std(axis=0)
features['biasproj']=np.c_[B.T@z['b2'],D.T@db]
init=np.c_[C0[:,:,0],ini['b1']]
def kernel(X):
    X=X-X.mean(axis=0)
    K=X@X.T
    return K/(np.trace(K)/12)
KI=kernel(init)
KN=kernel(np.c_[init,np.tanh(init/.04)*.04])
KS=kernel(features['stats'])
# Keep the model search entirely in weight space.
records=[]
for name,F in features.items():
    K0=kernel(F)
    for iname,IK in [('none',0*KI),('linear',KI),('saturating',KN),('stats',KS)]:
        blends=[0] if iname=='none' else [.1,.3,1,3,10]
        for blend in blends:
            K=K0+blend*IK
            K=K/(np.trace(K)/12)
            for alpha in np.logspace(-3,1,13):
                # Generalized least squares with an unpenalized intercept.
                P=np.zeros((len(good),3))
                for h,j in enumerate(good):
                    tr=good[good!=j]
                    A=K[np.ix_(tr,tr)]+alpha*np.eye(len(tr))
                    ai=np.linalg.solve(A,np.c_[np.ones(len(tr)),Y[tr]])
                    mean=ai[:,1:].sum(axis=0)/ai[:,0].sum()
                    coeff=ai[:,1:]-ai[:,[0]]*mean
                    P[h]=mean+K[j,tr]@coeff
                mse=np.mean((P-Y[good])**2,axis=0)
                A=K[np.ix_(good,good)]+alpha*np.eye(len(good))
                ai=np.linalg.solve(A,np.c_[np.ones(len(good)),Y[good]])
                mean=ai[:,1:].sum(axis=0)/ai[:,0].sum()
                coeff=ai[:,1:]-ai[:,[0]]*mean
                pred=mean+K[np.ix_(bad,good)]@coeff
                records.append((name,iname,blend,alpha,mse,P,pred))
mse=np.array([r[4] for r in records]);pred=np.array([r[6] for r in records]);loo=np.array([r[5] for r in records])
names=np.array([str(r[:4]) for r in records])
np.savez('/work/dc_models.npz',mse=mse,pred=pred,loo=loo,names=names)
np.set_printoptions(precision=4,suppress=True,linewidth=200)
for out in range(3):
    order=np.argsort(mse[:,out])
    print('\nOUTPUT',out,'best weight-only models')
    shown=set()
    for ix in order:
        r=records[ix]
        key=r[:3]
        if key in shown:continue
        shown.add(key)
        print(r[:4],'RMSE',mse[ix,out]**.5,'repair',pred[ix,:,out])
        if len(shown)==10:break
    ix=order[0]
    print('Best held-out predictions vs healthy entries',np.c_[good,loo[ix,:,out],Y[good,out]])
    selected=order[:100]
    print('Top100 repair mean, SD',pred[selected,:,out].mean(axis=0),pred[selected,:,out].std(axis=0))
