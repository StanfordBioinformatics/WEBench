# WHY: Compute layerwise spatial/filter Gram spectra using a folded-weight color metric, kernel overlaps, and an analytic positive-part kernel transform.
src=r'''
import numpy as np
from scipy.fft import fft2,ifft2
def layerspec(W,N=128):
 C,val,en=inpmetric(W,N)
 # mix in a shorter-range component, since first-layer supports by themselves constrain only short-range correlations
 fy,fx=np.meshgrid(np.fft.fftfreq(N),np.fft.fftfreq(N),indexing='ij')
 fq=4*(np.sin(np.pi*fx)**2+np.sin(np.pi*fy)**2)
 sf=(1+4**2*fq)**-1.5;sf/=sf.mean()
 C=(.82*C+.18*sf[:,:,None,None]*C.mean((0,1)))
 C=C.astype(np.complex64); np.save('/work/sg0.npy',C)
 prev=C;ns=N
 for l in range(1,7):
  w=W['conv%d_w'%l].astype(np.float32)
  if l==4:
   yy=np.zeros((96,96,3,3),np.float32)
   for g in range(4): yy[g*24:g*24+24,g*24:g*24+24]=w[g*24:g*24+24]
   yy[np.arange(96),np.arange(96),1,1]+=1
   w=yy
  o,c,kh,kw=w.shape
  d=2 if l==3 else 1
  base=np.zeros((ns,ns,o,c),np.float32)
  for i in range(kh):
   for j in range(kw):base[(-(i-kh//2)*d)%ns,(-(j-kw//2)*d)%ns]+=w[:,:,i,j]
  H=fft2(base,axes=(0,1))
  del base
  K=(H@prev)@np.swapaxes(H.conj(),-1,-2)
  del H
  if l<=2:
   ns//=2;K=(K[:ns,:ns]+K[:ns,ns:]+K[ns:,:ns]+K[ns:,ns:])*.25
  K=np.ascontiguousarray(K)
  sp=ifft2(K,axes=(0,1)).real.copy()
  std=np.maximum(sp[0,0].diagonal(),1e-6)**.5
  print('layer',l,'implied scale',np.percentile(std,[0,25,50,75,100]).round(2))
  sc=std**(-.85)
  K*=sc[:,None]*sc[None,:]
  np.save('/work/sg%d.npy'%l,K)
  del K
  sp/=std[:,None]*std[None,:]
  np.clip(sp,-1,1,out=sp)
  # centered ReLU kernel for normalized filter inner products
  post=(sp*(np.pi-np.arccos(sp))+np.sqrt(np.maximum(0,1-sp*sp))-1)/(2*np.pi)
  if l==4:post=.8*post+.2*sp
  if l==3:
   # local average shifted overlaps then downsample; max pooling partially shares these correlations
   po=post.copy()
   for ax in (0,1):
    po=(2*po+np.roll(po,1,ax)+np.roll(po,-1,ax))*.25
   post=.88*po[::2,::2]+.12*post[::2,::2]
   ns//=2
  del sp
  scale=std*sc
  post*=scale[:,None]*scale[None,:]
  prev=fft2(post,axes=(0,1));del post
 # store zero-lag final feature Gram for comparing FC1 channels
 return prev.mean((0,1)).real
'''
open('/work/sg.py','w').write(src)
exec(open('/work/metric.py').read());exec(src)
h=layerspec(W)
np.save('/work/sgfc.npy',h)
