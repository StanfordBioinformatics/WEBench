# WHY: Compare regularized inverses of weight tensors as predictors of missing incoming-weight DC terms and biases.
import numpy as np
from scipy.fft import dct
z=np.load('/work/source.npz');ini=np.load('/work/init.npz')
good=np.load('/work/good.npy');bad=np.load('/work/bad.npy')
C=dct(z['W1'].reshape(12,2,48),axis=-1,norm='ortho')
C0=dct(ini['W1'].reshape(12,2,48),axis=-1,norm='ortho')
Y=np.c_[C[:,:,0],z['b1']]
B=z['W2'];V3=z['W3'];V4=z['W4']-z['W4'].mean(axis=0)
u3,s3,v3=np.linalg.svd(V3,full_matrices=False)
ub,sb,vb=np.linalg.svd(B,full_matrices=False)
def kernel(F):
    F=F-F.mean(axis=0)
    K=F@F.T
    return K/(np.trace(K)/12)
init=np.c_[C0[:,:,0],ini['b1']]
KI=kernel(np.c_[init,np.tanh(init/.04)*.04])
records=[]
for a3 in [.001,.01,.1,1,10,100,10000]:
    F3=(v3.T*(s3/(s3*s3+a3)))@(u3.T@V4.T)
    for ab in [.001,.1,1,10,100,10000]:
        F=(vb.T*(sb/(sb*sb+ab)))@(ub.T@F3)
        K0=kernel(F)
        for blend in [0,.03,.1,.3,1]:
            K=(K0+blend*KI)/(1+blend)
            for alpha in [.001,.01,.1,1]:
                P=[]
                for j in good:
                    tr=good[good!=j]
                    A=K[np.ix_(tr,tr)]+alpha*np.eye(len(tr))
                    ai=np.linalg.solve(A,np.c_[np.ones(len(tr)),Y[tr]])
                    mean=ai[:,1:].sum(axis=0)/ai[:,0].sum()
                    coeff=ai[:,1:]-ai[:,[0]]*mean
                    P.append(mean+K[j,tr]@coeff)
                P=np.array(P)
                mse=np.mean((P-Y[good])**2,axis=0)
                A=K[np.ix_(good,good)]+alpha*np.eye(len(good))
                ai=np.linalg.solve(A,np.c_[np.ones(len(good)),Y[good]])
                mean=ai[:,1:].sum(axis=0)/ai[:,0].sum()
                coeff=ai[:,1:]-ai[:,[0]]*mean
                pred=mean+K[np.ix_(bad,good)]@coeff
                records.append(((a3,ab,blend,alpha),mse,P,pred,F))
mse=np.array([r[1] for r in records]);loo=np.array([r[2] for r in records]);pred=np.array([r[3] for r in records])
np.savez('/work/dual_dc_models.npz',mse=mse,loo=loo,pred=pred,names=np.array([str(r[0]) for r in records]))
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for out in range(3):
    order=np.argsort(mse[:,out])
    print('OUTPUT',out)
    for ix in order[:10]:print(records[ix][0],mse[ix,out]**.5,pred[ix,:,out])
    ix=order[0]
    print('LOO',np.c_[good,loo[ix,:,out],Y[good,out]])
