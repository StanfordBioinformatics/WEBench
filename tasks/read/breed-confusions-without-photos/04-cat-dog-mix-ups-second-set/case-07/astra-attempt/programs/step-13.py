# WHY: Compute spectral, weight-only texture signatures under the previously constructed stationary patch metric.
import numpy as np
from scipy.optimize import nnls
w=np.load("/work/weights_copy.npz")
p=np.load("/work/patch_metric.npz")
K=w["conv1_w"].reshape(32,45)
yx=np.array([(y,x) for y in range(3) for x in range(5)])
dist=((yx[:,None]-yx[None,:])**2).sum(2)
colors=[np.array(v,dtype=float) for v in [(1,1,1),(1,-1,0),(1,1,-2),(1,0,0),(0,1,0),(0,0,1)]]
colors=[v/np.linalg.norm(v) for v in colors]
basis=[];names=[]
for ci,c in enumerate(colors):
 for ell in [0,.5,1,2,4,100]:
    T=np.eye(15) if ell==0 else np.exp(-dist/(2*ell*ell))
    basis.append(np.kron(np.outer(c,c),T));names.append((ci,ell))
F=np.column_stack([np.einsum("ij,jk,ik->i",K,Q,K) for Q in basis])
coef=nnls(np.vstack([F,.02*np.eye(len(basis))]),np.r_[p["sigma"]**2,np.zeros(len(basis))],maxiter=10000)[0]
N=64
xx=np.minimum(np.arange(N),N-np.arange(N))
dd=xx[:,None]**2+xx[None,:]**2
P=np.zeros((3,3,N,N))
for v,(ci,ell) in zip(coef,names):
    if v<1e-10:continue
    if ell==0: z=np.zeros((N,N));z[0,0]=1
    elif ell==100:z=np.ones((N,N))
    else:z=np.exp(-dd/(2*ell*ell))
    spec=np.maximum(np.fft.fft2(z).real,0)
    P+=v*np.outer(colors[ci],colors[ci])[:,:,None,None]*spec
WF=np.fft.fft2(w["conv1_w"],s=(N,N))
V=np.einsum("abxy,ibxy->iaxy",P,WF)
lum=np.abs(V.sum(1)/np.sqrt(3))**2
chrom=np.abs(V[:,0]-V[:,2])**2/2
freq=np.fft.fftfreq(N)
r=np.sqrt(freq[:,None]**2+freq[None,:]**2)
bands=[(0,.03),(.03,.10),(.10,.20),(.20,.35),(.35,1)]
fac=np.exp(-.5*(p["beta"]/p["sigma"])**2)/(np.sqrt(2*np.pi)*p["sigma"])
desc=np.column_stack([((lum*((r>=lo)&(r<hi))).sum((1,2))*fac)/N**2 for lo,hi in bands])
cdesc=np.column_stack([((chrom*((r>=lo)&(r<hi))).sum((1,2))*fac)/N**2 for lo,hi in bands])
# Normalize descriptor columns only to make different frequency bands legible.
desc/=np.linalg.norm(desc,axis=0)
cdesc/=np.linalg.norm(cdesc,axis=0)
np.set_printoptions(precision=3,suppress=True,linewidth=180)
print("bands",bands)
for filename,keys in [
("/work/filter_associations.npz",["linear","deconv"]),
("/work/normalized_associations.npz",["whiten025","whiten05","deconv_center"]),
("/work/gated_weight_products.npz",["1"])]:
    a=np.load(filename)
    for key in keys:
        B=a[key];B=B/np.linalg.norm(B,axis=1,keepdims=True)
        print("\n",key,"luminance bands\n",B@desc)
        print("pair contrasts\n",np.array([(B[i]-B[j])@desc for i,j in [(0,4),(1,3),(2,6),(5,7)]]))
        print("pair chromatic contrasts\n",np.array([(B[i]-B[j])@cdesc for i,j in [(0,4),(1,3),(2,6),(5,7)]]))
np.savez("/work/spectral_metric.npz",luminance=desc,chromatic=cdesc,bands=np.array(bands))
