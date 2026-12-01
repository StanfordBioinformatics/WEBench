# WHY: Analyze spectra and color components of conv1 weights, then summarize
# their algebraic associations with output rows. This does not evaluate inputs.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=180)
A=np.load("/work/static_weights.npz")
K=A["conv1_w"]
P=np.load("/work/projections.npz")
V=np.load("/work/path_variants.npz")
D=np.load("/work/decompositions.npz")
L=K.sum(1)
print("Luminance kernels")
for i in range(32):
    print(i,"bias",round(float(A["conv1_b"][i]),2),"\n",L[i].round(2))
dc=K.sum((2,3))
ratio=np.linalg.norm(dc,axis=1)/(np.sqrt(15)*np.linalg.norm(K.reshape(32,-1),axis=1))
cols=np.where(ratio>.28)[0]
print("COLOR FILTERS",cols)
for tag,C in [("linear",P["at1"]),("center",D["centerboth"]),("clipcenter",V["clip_center"])]:
    C=C/np.linalg.norm(C,axis=1,keepdims=True)
    print(tag,"color-column coefficients\n",C[:,cols])
    print(tag,"color-only RGB\n",(C*ratio**2)@dc)
# Fourier energies at coarse, medium and fine spatial scales.
z=np.fft.fft2(L,s=(64,64))
fy=np.fft.fftfreq(64)[:,None]; fx=np.fft.fftfreq(64)[None,:]
rad=np.sqrt(fx**2+fy**2)
features=[]
for lo,hi in [(0,.12),(.12,.25),(.25,.4),(.4,.72)]:
    mask=(rad>=lo)&(rad<hi)
    features.append(np.sqrt(np.mean(abs(z[:,mask])**2,axis=1)))
features=np.array(features).T
print("conv1 frequency RMS bands\n",features)
for tag,C in [("linear",P["at1"]),("center",D["centerboth"]),("clipcenter",V["clip_center"])]:
    C=C/np.linalg.norm(C,axis=1,keepdims=True)
    print(tag,"spectral path summaries\n",C@features)
