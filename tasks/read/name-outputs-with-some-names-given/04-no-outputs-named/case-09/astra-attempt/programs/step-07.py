# WHY: Compute class-aligned Fourier statistics of weight kernels and their
# products. This is a spectral weight analysis, not evaluation on test patterns.
import numpy as np
from scipy.special import ndtr
np.set_printoptions(precision=2,suppress=True,linewidth=180)
B=np.load("/work/bias_alignments.npz")
C={i:B[f"c{i}"] for i in range(1,7)}
F=W["fc2_w"]-W["fc2_w"].mean(axis=0)
# Class-aligned, signed channel directions.
d=F@W["fc1_w"]
Ds={6:d}
for i in [6,5,4,3,2]:
    a=C[i]+np.eye(96) if i==4 else C[i]
    d=d@a
    d/=np.sqrt(np.mean(d*d))
    Ds[i-1]=d
K1=W["conv1_w"]
# Compose conv2 and conv1 as a weight tensor; do not apply it to any input.
K2=np.zeros((64,3,11,9))
for y in range(5):
    for x in range(3):
        K2[:,:,2*y:2*y+3,2*x:2*x+5]+=np.einsum("oi,icyx->ocyx",W["conv2_w"][:,:,y,x],K1)
K3=np.zeros((96,3,27,25))
for y in range(3):
    for x in range(3):
        K3[:,:,8*y:8*y+11,8*x:8*x+9]+=np.einsum("oi,icyx->ocyx",W["conv3_w"][:,:,y,x],K2)
freq=np.fft.fftfreq(64)
fy,fx=np.meshgrid(freq,freq,indexing="ij")
r=np.sqrt(fx*fx+fy*fy)
features={}
for l,k in [(1,K1),(2,K2),(3,K3)]:
    z=np.fft.fft2(k,s=(64,64),axes=(-2,-1))
    lum=np.sum(z,axis=1)/np.sqrt(3)
    chrom=np.sum(abs(z)**2,axis=1)-abs(lum)**2
    spec=abs(lum)**2
    rownorm=np.linalg.norm(k.reshape(k.shape[0],-1),axis=1)
    metrics={}
    for lo,hi in [(0,.0625),(.0625,.125),(.125,.25),(.25,.5),(.5,.72)]:
        mask=(r>=lo)&(r<hi)
        metrics[f"freq{lo:g}-{hi:g}"]=(spec[:,mask].mean(axis=1))**0.5
    metrics["all_luma"]=np.sqrt(np.mean(spec,axis=(1,2)))
    metrics["all_chroma"]=np.sqrt(np.maximum(np.mean(chrom,axis=(1,2)),0))
    metrics["vertical"]=np.sqrt(spec[:,abs(fx)>2*abs(fy)].mean(axis=1))
    metrics["horizontal"]=np.sqrt(spec[:,abs(fy)>2*abs(fx)].mean(axis=1))
    metrics["DC_luma"]=np.sum(k,axis=(1,2,3))
    metrics["DC_warm"]=np.sum(k[:,0]-k[:,2],axis=(1,2))
    a=np.column_stack([Ds[l]@v for v in metrics.values()])
    a=(a-a.mean(axis=0))/np.maximum(a.std(axis=0),1e-12)
    features[f"layer{l}"]=a
    print("LAYER",l,list(metrics))
    print(np.column_stack((np.arange(12),a)))
np.savez("/work/spectral_features.npz",**features)
np.savez("/work/class_weight_directions.npz",**{f"d{k}":v for k,v in Ds.items()})
