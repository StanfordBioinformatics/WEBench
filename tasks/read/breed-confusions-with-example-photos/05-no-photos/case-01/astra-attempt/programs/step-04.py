# WHY: Compose convolution weight tensors and compare their spectral/color descriptors with head weight directions.
# These are filter products, not network evaluations on images.
import numpy as np
from scipy.special import expit
z=np.load("/work/source_weights.npz")
C={}
for l in range(1,7):
    a=z[f"conv{l}_w"]
    if l==4:
        t=np.zeros((96,96,3,3))
        for g in range(4):
            t[g*24:(g+1)*24,g*24:(g+1)*24]=a[g*24:(g+1)*24]
        a=t
    C[l]=a
K1=C[1]
K2=np.zeros((64,3,11,9))
for y in range(5):
 for x in range(3):
    K2[:,:,2*y:2*y+3,2*x:2*x+5]+=np.einsum("oi,icab->ocab",C[2][:,:,y,x],K1)
K3=np.zeros((96,3,27,25))
for y in range(3):
 for x in range(3):
    K3[:,:,8*y:8*y+11,8*x:8*x+9]+=np.einsum("oi,icab->ocab",C[3][:,:,y,x],K2)
np.savez("/work/composed_filters.npz",K1=K1,K2=K2,K3=K3)
pairs=[(0,5),(1,3),(2,6),(4,7)]
for level,K in [(1,K1),(2,K2),(3,K3)]:
    dc=K.sum((2,3))
    # Signed RGB sums, color-opponent squared norms, and luminance-filter power.
    L=K.sum(1)/np.sqrt(3)
    fft=np.fft.fft2(L,s=(64,64))
    power=np.abs(fft)**2
    fy=np.fft.fftfreq(64)[:,None]; fx=np.fft.fftfreq(64)[None,:]
    rad=np.sqrt(fy**2+fx**2)
    desc={
      "DC red-green":dc[:,0]-dc[:,1],
      "DC yellow-blue":(dc[:,0]+dc[:,1])/2-dc[:,2],
      "DC brightness":dc.sum(1),
      "DC achromatic power":dc.sum(1)**2/3,
      "DC chromatic power":((dc-dc.mean(1,keepdims=True))**2).sum(1),
      "luminance spatial power":(L**2).sum((1,2))-L.sum((1,2))**2/(L.shape[1]*L.shape[2]),
      "spectral centroid":(power*rad).sum((1,2))/(power.sum((1,2))+1e-30),
      "high frequency fraction":(power*(rad>.3)).sum((1,2))/(power.sum((1,2))+1e-30),
    }
    # Unitless correlations of filter descriptors and class weight coefficients.
    vals={k:[] for k in desc}
    for pos in [False,True]:
     for centered in [False,True]:
      if pos and not centered: continue  # Uncentered positive paths lose class distinctions.
      for bw in [0.,1.,2.]:
        H=np.maximum(z["fc1_w"],0) if pos else z["fc1_w"]
        A=z["fc2_w"]@H
        for l in range(6,level,-1):
            if bw: A=A*(2*expit(bw*z[f"conv{l}_b"]))[None,:]
            B=(np.maximum(C[l],0) if pos else C[l]).sum((2,3))
            if centered: B=B-B.mean(0,keepdims=True)
            if l==4: B=B+np.eye(96)
            A=A@B
        D=np.array([A[p]-A[q] for p,q in pairs])
        D=D-D.mean(1,keepdims=True)
        D=D/(np.linalg.norm(D,axis=1,keepdims=True)+1e-30)
        for k,v in desc.items():
            v=v-v.mean(); v=v/(np.linalg.norm(v)+1e-30)
            vals[k].append(D@v)
    print("\nLAYER",level,"pairs",pairs)
    for k,v in vals.items():
        v=np.array(v)
        print(k,"median",np.round(np.median(v,axis=0),3),
              "range",np.round(np.stack([v.min(0),v.max(0)],1),3).tolist())
