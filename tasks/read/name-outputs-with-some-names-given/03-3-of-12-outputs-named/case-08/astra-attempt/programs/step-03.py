# WHY: Relate class-specific backward weight directions to colour/texture descriptors of first-layer kernels, using only weight algebra.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
D=np.load("/work/weight_summary.npz")
T=np.asarray(W["conv1_w"],float)
n=np.linalg.norm(T.reshape(32,-1),axis=1)
rgb=T.sum((2,3))
lum=T.sum(1)/np.sqrt(3)
# Kernel spectral moments are descriptors of weights, not responses to any input.
P=np.abs(np.fft.fft2(T,s=(32,32),axes=(-2,-1)))**2
fy=np.fft.fftfreq(32)[:,None]; fx=np.fft.fftfreq(32)[None,:]
P=P.sum(1)
freq=(P*(fx*fx+fy*fy)).sum((1,2))/P.sum((1,2))
lo=(P*((fx*fx+fy*fy)<.06)).sum((1,2))/P.sum((1,2))
ach=(lum**2).sum((1,2))/(n*n)
dc=np.linalg.norm(rgb,axis=1)/(np.sqrt(15)*n)
print("filter id norm freq lowfreq achrom DC RGB")
for k in range(32):
    print(k, np.round([n[k],freq[k],lo[k],ach[k],dc[k]],3),np.round(rgb[k],2))
for mode in ["signed","positive-backward"]:
    R=np.load("/work/assoc_"+mode+".npz")["conv1"]
    R=R*n
    R=R/(np.linalg.norm(R,axis=1,keepdims=True)+1e-12)
    print("\nMODE",mode)
    for group in [[0,3,4],[1,2,7],[5,6,8],[9,10,11]]:
        A=R[group]; A=A-A.mean(0)
        ix=np.argsort(np.linalg.norm(A,axis=0))[::-1][:16]
        print("units",group,"filters",ix)
        print(np.round(A[:,ix],3))
    props=np.array([freq,lo,ach,dc,rgb[:,0]/n-rgb[:,2]/n,rgb.sum(1)/n])
    print("weighted descriptors [frequency, lowfreq, achromatic, DC, red-blue, brightness]:")
    print(np.round(R@props.T,3))
np.savez("/work/filter_descriptors.npz",norm=n,rgb=rgb,freq=freq,low=lo,ach=ach,dc=dc)
