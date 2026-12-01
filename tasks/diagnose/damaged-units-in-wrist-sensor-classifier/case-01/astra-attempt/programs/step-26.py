# WHY: Check temporal-filter magnitude calibration using only held-out predictions of intact weight rows.
import numpy as np
from scipy.fft import dct
z=np.load('/work/source.npz');good=np.load('/work/good.npy');bad=np.load('/work/bad.npy')
diag=np.load('/work/assembled_diagnostics.npz')
C=dct(z['W1'].reshape(12,2,48),axis=-1,norm='ortho')
P=diag['temporal_loo'].copy()
P[:,:,0]=diag['dc_loo'][:,:2]
weight=np.ones((2,48))*.15;weight[:,0]=0;weight[:,1:4]=[4,2,1];weight[:,4:10]=.5
baseerr=np.mean(np.sum((P-C[good])**2*weight,axis=(1,2)))
print('Current non-DC held-out weight error',baseerr)
print('Rows: predicted/true total norm; predicted/true HR-low and step-low norms')
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print(np.c_[good,np.linalg.norm(P.reshape(9,-1),axis=1),np.linalg.norm(C[good].reshape(9,-1),axis=1),
            np.linalg.norm(P[:,0,1:8],axis=1),np.linalg.norm(C[good,0,1:8],axis=1),
            np.linalg.norm(P[:,1,1:8],axis=1),np.linalg.norm(C[good,1,1:8],axis=1)])
records=[]
for cutoff in [4,8,12,48]:
 for separate in [False,True]:
  for power in [0,.125,.25,.375,.5,.75,1]:
   PP=P.copy()
   for k,j in enumerate(good):
    tr=good[good!=j]
    if separate:
     target=np.sqrt(np.mean(np.sum(C[tr,:,1:cutoff]**2,axis=2),axis=0))
     actual=np.sqrt(np.sum(PP[k,:,1:cutoff]**2,axis=1))
     scale=(target/np.maximum(actual,.05))**power
     PP[k,:,1:cutoff]*=scale[:,None]
    else:
     target=np.sqrt(np.mean(np.sum(C[tr,:,1:cutoff]**2,axis=(1,2))))
     actual=np.linalg.norm(PP[k,:,1:cutoff])
     PP[k,:,1:cutoff]*=(target/max(actual,.05))**power
   err=np.mean(np.sum((PP-C[good])**2*weight,axis=(1,2)))
   records.append((err,cutoff,separate,power,PP))
records.sort(key=lambda r:r[0])
print('Best magnitude calibrations')
for r in records[:12]:print(r[:4])
np.savez('/work/magnitude_calibration.npz',
         scores=np.array([r[0] for r in records]),
         configs=np.array([[r[1],int(r[2]),r[3]] for r in records]),
         loo=np.array([r[4] for r in records]))
