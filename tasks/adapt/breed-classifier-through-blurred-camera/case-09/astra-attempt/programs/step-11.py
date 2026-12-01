# WHY: Compute region-specific norms of convolution-weight operators, not responses to images.
import sys,numpy as np
sys.path.insert(0,"/work")
from weight_ops import select,axgram,energy,spatial_products
W=np.load("/work/source_arrays.npz");M=np.load("/work/final_metric.npz")
B=np.load("/work/camera_grams.npz")["B"]
n=64;d=np.arange(n)[:,None]-np.arange(n)[None,:]
Fy=select(n,range(-1,2));Fx=select(n,range(-2,3))
regions={
"interior":(np.arange(1,32),np.arange(1,31)),
"top":(np.array([0]),np.arange(1,31)),
"left":(np.arange(1,32),np.array([0])),
"right":(np.arange(1,32),np.array([31])),
"top-left":(np.array([0]),np.array([0])),
"top-right":(np.array([0]),np.array([31])),
}
out={}
for name,(iy,ix) in regions.items():
    fh=Fy[:,iy];fw=Fx[:,ix]
    H=np.zeros((15,15));G=H.copy();J=H.copy()
    for s,a in zip(M["scales"],M["sw"]):
        C=np.exp(-d*d/(2*s*s))
        H+=a*np.kron(axgram(fh,B@C@B.T),axgram(fw,B@C@B.T))
        G+=a*np.kron(axgram(fh,B@C),axgram(fw,B@C))
        J+=a*np.kron(axgram(fh,C),axgram(fw,C))
    kn=M["k_normalized"];k0=W["conv1_w"]
    e0=energy(k0,J,M["color"]);en=energy(kn,H,M["color"])
    cross=np.einsum("nij,ij->n",spatial_products(kn,k0,M["color"]),G)
    print(name,"aggregate squared-norm ratio",en.sum()/e0.sum(),
          "per-channel norm ratio median/max",np.median(np.sqrt(en/e0)),np.sqrt(en/e0).max(),
          "relative operator error",(e0+en-2*cross).sum()/e0.sum())
    print(" highpass channels 5,7,9,10,18,25 ratios:",
          np.round(np.sqrt(en/e0)[[5,7,9,10,18,25]],3))
    out.update({name+"_"+key:val for key,val in zip(["H","G","J"],[H,G,J])})
np.savez("/work/regional_grams.npz",**out)
