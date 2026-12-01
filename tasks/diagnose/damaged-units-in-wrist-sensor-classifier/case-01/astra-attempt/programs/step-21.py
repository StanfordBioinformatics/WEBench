# WHY: Refine and inspect initialization-aware weight alignment, scoring only held-out intact weights.
import numpy as np
from scipy.fft import dct
z=np.load('/work/source.npz');ini=np.load('/work/init.npz')
good=np.load('/work/good.npy');bad=np.load('/work/bad.npy')
C=dct(z['W1'].reshape(12,2,48),axis=-1,norm='ortho')
C0=dct(ini['W1'].reshape(12,2,48),axis=-1,norm='ortho')
Y=np.c_[C[:,:,0],z['b1']]
fw=np.load('/work/forward_dc_cv.npz')
np.set_printoptions(precision=4,suppress=True,linewidth=200)
for out in [0,2]:
    order=np.argsort(np.nan_to_num(fw['mse'][:,out],nan=np.inf))
    print('Forward output',out)
    for j in order[:8]:
        print(fw['names'][j],np.sqrt(fw['mse'][j,out]),fw['pred'][j,:,out])
    j=order[0]
    print('LOO',np.c_[good,fw['loo'][j,:,out],Y[good,out]])
B=z['W2'];B0=ini['W2'];V4=z['W4']-z['W4'].mean(axis=0)
def kernel(F):
    F=F-F.mean(axis=0);K=F@F.T
    return K/(np.trace(K)/12)
init=np.c_[C0[:,:,0],ini['b1']]
KI=kernel(np.c_[init,np.tanh(init/.04)*.04])
up=np.load('/work/update_bias_features.npz')
KU=kernel(np.c_[up['average/db2'],up['average/b2']])
records=[]
for frac in [0,.25,.5,.75,1]:
 Bb=B0+frac*(B-B0)
 for n4,Vv4 in [('final',V4),('delta',z['W4']-ini['W4']),
                ('positive',np.maximum(z['W4'],0))]:
  for n3,Vv3 in [('final',z['W3']),('delta',z['W3']-ini['W3']),
                 ('negative',np.minimum(z['W3'],0))]:
   F=(Vv4@Vv3@Bb).T;F-=F.mean(axis=0)
   U,s,V=np.linalg.svd(F,full_matrices=False)
   for white in [0,.5]:
    K0=kernel(U*s[None,:]**(1-white))
    for kn,KK in [('none',0*KI),('init',KI),('update',KU)]:
     for blend in ([0] if kn=='none' else [.03,.1,.3,1]):
      K=(K0+blend*KK)/(1+blend)
      for alpha in [.001,.01,.1,1]:
       pp=[]
       for j in good:
        tr=good[good!=j]
        A=K[np.ix_(tr,tr)]+alpha*np.eye(len(tr))
        ai=np.linalg.solve(A,np.c_[np.ones(len(tr)),Y[tr]])
        mean=ai[:,1:].sum(axis=0)/ai[:,0].sum()
        coeff=ai[:,1:]-ai[:,[0]]*mean
        pp.append(mean+K[j,tr]@coeff)
       pp=np.array(pp);mse=np.mean((pp-Y[good])**2,axis=0)
       A=K[np.ix_(good,good)]+alpha*np.eye(len(good))
       ai=np.linalg.solve(A,np.c_[np.ones(len(good)),Y[good]])
       mean=ai[:,1:].sum(axis=0)/ai[:,0].sum()
       coeff=ai[:,1:]-ai[:,[0]]*mean
       pb=mean+K[np.ix_(bad,good)]@coeff
       records.append(((frac,n4,n3,white,kn,blend,alpha),mse,pp,pb))
mse=np.array([r[1] for r in records]);pred=np.array([r[3] for r in records]);loo=np.array([r[2] for r in records])
np.savez('/work/initpath_dc_cv.npz',mse=mse,pred=pred,loo=loo,names=np.array([str(r[0]) for r in records]))
for out in [0,1,2]:
    order=np.argsort(mse[:,out])
    print('Initialization-path inverse models output',out)
    shown=set()
    for ix in order:
        key=records[ix][0][:6]
        if key in shown:continue
        shown.add(key)
        print(records[ix][0],mse[ix,out]**.5,pred[ix,:,out])
        if len(shown)==10:break
    ix=order[0]
    print('LOO',np.c_[good,loo[ix,:,out],Y[good,out]])
