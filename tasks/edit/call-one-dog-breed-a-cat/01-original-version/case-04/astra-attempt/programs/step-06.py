# WHY: Compose convolutional kernels algebraically to inspect their spatial weight structure.
# No image is supplied, and no network output or activation is computed.
import numpy as np
from scipy.fft import rfft2, irfft2
from scipy.ndimage import zoom
N=96
def fftbank(a, dil):
    out=np.zeros((a.shape[0],a.shape[1],N,N))
    for y in range(a.shape[2]):
        for x in range(a.shape[3]):
            out[:,:,y*dil,x*dil]=a[:,:,y,x]
    return np.moveaxis(rfft2(out),[2,3],[0,1])
P=fftbank(W["conv1_w"],1)
for i,dil in [(2,2),(3,8)]:
    K=fftbank(W[f"conv{i}_w"],dil)
    P=K@P
    del K
# Pooling is represented only by an averaging kernel for this linear weight-path comparison.
pool=np.zeros((N,N)); pool[0,0]=pool[4,0]=pool[0,4]=pool[4,4]=.25
P=P*rfft2(pool)[:,:,None,None]
K=fftbank(W["conv4_w"],8)
Q=P.copy()
for g in range(4):
    sl=slice(24*g,24*(g+1))
    Q[:,:,sl,:]+=K[:,:,sl,:]@P[:,:,sl,:]
P=Q; del Q,K
for i,dil in [(5,8),(6,8)]:
    K=fftbank(W[f"conv{i}_w"],dil)
    P=K@P
    del K
T=irfft2(np.moveaxis(P,[0,1],[2,3]),s=(N,N))[:,:,:95,:93]
np.save("/work/linear_weight_templates.npy",T)
labels=np.load("/work/path_signatures.npz")["labels"]
# Coarse luminance structure of normalized, mean-subtracted cluster templates.
F=T.reshape(128,-1)
Fn=F/np.linalg.norm(F,axis=1,keepdims=True)
chars=" .:-=+*#%@"
for c in np.unique(labels):
    ix=np.where(labels==c)[0]
    v=Fn[ix].mean(0)-Fn.mean(0)
    t=v.reshape(3,95,93)
    lum=t.mean(0)
    small=zoom(lum,(12/95,12/93),order=1)
    small=small/(np.max(np.abs(small))+1e-20)
    print("\ncluster",c,"channels",ix)
    print("RGB sums",np.round(t.sum((1,2))/(np.linalg.norm(t.sum((1,2)))+1e-20),3),
          "luminance energy",round(float(np.linalg.norm(lum)*np.sqrt(3)/np.linalg.norm(t)),3))
    for row in small:
        print("".join(chars[int(np.clip((v+1)*4.5,0,9))] for v in row))
