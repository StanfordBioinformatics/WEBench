# WHY: Select a temporal repair mechanism by predicting held-out healthy weight rows, not outputs or activations.
import numpy as np
from scipy.fft import dct,idct
from scipy.ndimage import shift
z=np.load('/work/source.npz');ini=np.load('/work/init.npz')
good=np.load('/work/good.npy');bad=np.load('/work/bad.npy')
C=dct(z['W1'].reshape(12,2,48),axis=-1,norm='ortho')
C0=dct(ini['W1'].reshape(12,2,48),axis=-1,norm='ortho')
groups=[(1,2),(2,3),(3,4),(4,6),(6,10),(10,16),(16,24),(24,48)]
# Non-DC spectral predictions, each fitted only to the intact weight tensors.
def spectral(tr,alpha,cross,nonlinear,power):
    P=C0.copy()
    for h in range(2):
        for lo,hi in groups:
            X=C0[:,:,lo:hi].transpose(0,2,1)
            if not cross:X=X[:,:,[h]]
            if nonlinear:
                X=np.concatenate([X,np.tanh(X/.05)*.05],axis=2)
            X=X.reshape(12,hi-lo,-1)
            y=C[:,h,lo:hi]
            xx=X[tr].reshape(-1,X.shape[-1]);yy=y[tr].ravel()
            penalty=alpha*np.mean(np.sum(xx**2,axis=0))
            coef=np.linalg.solve(xx.T@xx+penalty*np.eye(xx.shape[1]),xx.T@yy)
            P[:,h,lo:hi]=X@coef
    if power:
        for h in range(2):
            target=np.mean(np.linalg.norm(C[tr,h,1:8],axis=1))
            norms=np.linalg.norm(P[:,h,1:8],axis=1)
            P[:,h,1:]*=(target/np.maximum(norms,.02))[:,None]**power
    return P
# Convolutional feature design with either symmetric or asymmetric lag responses.
A0=ini['W1'].reshape(12,2,48)
A0=A0-A0.mean(axis=2,keepdims=True)
def conv_features(width,sym,mode):
    fs=[]
    for c in range(2):
        for lag in (range(width+1) if sym else range(-width,width+1)):
            a=A0[:,c]
            if mode=='zero':
                def sh(l):
                    b=np.zeros_like(a)
                    if l>=0:b[:,l:]=a[:,:48-l]
                    else:b[:,:l]=a[:,-l:]
                    return b
            else:
                ap=np.pad(a,((0,0),(width,width)),mode=mode)
                def sh(l):return ap[:,width-l:width-l+48]
            v=sh(lag)
            if sym and lag:v=(v+sh(-lag))/2
            v-=v.mean(axis=1,keepdims=True)
            fs.append(v)
    return np.stack(fs,axis=-1)
weight=np.ones((2,48));weight[:,0]=0
weight[:,:4]=np.array([0,4,2,1])[None,:]
weight[:,4:10]=.5
weight[:,10:]=.15
results=[]
for cross in [False,True]:
 for nonlinear in [False,True]:
  for alpha in [.01,.1,1,3]:
   for power in [0,.5,1]:
    P=np.array([spectral(good[good!=j],alpha,cross,nonlinear,power)[j] for j in good])
    err=np.mean(np.sum((P-C[good])**2*weight,axis=(1,2)))
    name=('spectral',alpha,cross,nonlinear,power)
    results.append((err,name,P))
for width in [3,7,15,23,47]:
 for sym in [True,False]:
  for mode in ['zero','reflect']:
   F=conv_features(width,sym,mode)
   Fd=dct(F,axis=1,norm='ortho')
   for alpha in [.01,.1,1,10,100]:
    preds=np.zeros_like(C)
    for j in good:
      tr=good[good!=j]
      for h in range(2):
        sw=np.sqrt(weight[h])
        xx=(Fd[tr]*sw[None,:,None]).reshape(-1,F.shape[-1])
        yy=(C[tr,h]*sw).ravel()
        ridge=alpha*np.trace(xx.T@xx)/xx.shape[1]
        coef=np.linalg.solve(xx.T@xx+ridge*np.eye(xx.shape[1]),xx.T@yy)
        preds[j,h]=Fd[j]@coef
    err=np.mean(np.sum((preds[good]-C[good])**2*weight,axis=(1,2)))
    results.append((err,('conv',width,sym,mode,alpha),preds[good]))
results.sort(key=lambda a:a[0])
print('Best non-DC weight reconstruction scores')
for err,name,p in results[:25]:
 print(round(err,6),name,'first-three-mode RMSE',np.sqrt(np.mean((p[:,:,1:4]-C[good,:,1:4])**2,axis=(0,2))))
np.savez('/work/temporal_cv.npz',scores=np.array([r[0] for r in results]),
         names=np.array([str(r[1]) for r in results]),preds=np.array([r[2] for r in results]))
# Save reusable helper definitions without any network-evaluation code.
import inspect
with open('/work/temporal_helpers.py','w') as f:
 f.write("import numpy as np\nfrom scipy.fft import dct,idct\n")
 f.write("z=np.load('/work/source.npz');ini=np.load('/work/init.npz')\n")
 f.write("good=np.load('/work/good.npy');bad=np.load('/work/bad.npy')\n")
 f.write("C=dct(z['W1'].reshape(12,2,48),axis=-1,norm='ortho')\n")
 f.write("C0=dct(ini['W1'].reshape(12,2,48),axis=-1,norm='ortho')\n")
 f.write("groups="+repr(groups)+"\n")
 f.write(inspect.getsource(spectral))
 f.write("A0=ini['W1'].reshape(12,2,48);A0=A0-A0.mean(axis=2,keepdims=True)\n")
 f.write(inspect.getsource(conv_features))
 f.write("weight=np.ones((2,48));weight[:,0]=0;weight[:,:4]=np.array([0,4,2,1])[None,:];weight[:,4:10]=.5;weight[:,10:]=.15\n")
