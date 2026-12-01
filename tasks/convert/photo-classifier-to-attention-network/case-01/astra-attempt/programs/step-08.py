# WHY: Compute weighted Tucker factors of convolution-weight products, with no behavior-based objective.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'; os.environ['OMP_NUM_THREADS']='2'
import numpy as np
T=np.load('/work/kernel_tensor.npy')
m=np.load('/work/operator_meta.npz'); d=np.load('/work/derived.npz')
hin=np.tile(d['gamma1'],4).astype(np.float32)
hout=np.linalg.norm(m['output_weights'],axis=0).astype(np.float32)
hout/=np.sqrt(np.mean(hout**2))
Tw=T*hout[:,None,None,None]*hin[None,:,None,None]
X=Tw.transpose(1,0,2,3).reshape(128,-1)
G=X@X.T
ev,V=np.linalg.eigh(G.astype(np.float64)); ix=np.argsort(-ev); ev=ev[ix]; V=V[:,ix]
print('input projection energy',[(r,float(ev[:r].sum()/ev.sum())) for r in (16,24,32,40,48,64)])
Vin=V[:,:32].astype(np.float32)
del X,G
# C retains the output weighting and removes input weighting from the eventual encoder.
C=np.einsum('oipq,ir->orpq',Tw,Vin,optimize=True)
X=C.reshape(128,-1)
G=X@X.T
ev2,U=np.linalg.eigh(G.astype(np.float64)); ix=np.argsort(-ev2); ev2=ev2[ix]; U=U[:,ix]
print('output projection energy',[(r,float(ev2[:r].sum()/ev2.sum())) for r in (16,24,32,40,48,64)])
Uout=U[:,:32].astype(np.float32)
core=(Uout.T@X).reshape(32,32,64,64)
Rin=Vin.T/hin[None,:]
Lout=Uout/hout[:,None]
total=np.sum(Tw.astype(np.float64)**2)
print('combined retained energy',np.sum(core.astype(np.float64)**2)/total)
np.savez('/work/tucker.npz',core=core,Rin=Rin,Lout=Lout,hout=hout,hin=hin,
         total_energy=np.array(total))
