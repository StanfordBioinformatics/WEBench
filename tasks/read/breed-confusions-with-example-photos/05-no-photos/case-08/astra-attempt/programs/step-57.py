# WHY: Compare output-linked first-layer filter spectra using weight products only.
# These are algebraic associations, not hidden activations or network outputs for an input.
import numpy as np
D=np.load("/work/source_weights.npz")
G=np.load("/work/weight_geometry.npz")
P=G["P"].copy()
np.set_printoptions(precision=3,suppress=True,linewidth=150)
B=np.array([[1,1,1],[1,-1,0],[1,1,-2]],float)
B/=np.linalg.norm(B,axis=1,keepdims=True)
K=np.einsum("ac,ichw->iahw",B,D["conv1_w"])
F=np.fft.fft2(K,s=(32,32),axes=(-2,-1))
E=np.abs(F)**2
fy,fx=np.meshgrid(np.fft.fftfreq(32),np.fft.fftfreq(32),indexing="ij")
rad=np.sqrt(fx**2+fy**2)
features=[]
labels=[]
for color,name in enumerate(["luminance","red-green","yellow-blue"]):
    for lo,hi in [(0,.12),(.12,.28),(.28,.71)]:
        mask=(rad>=lo)&(rad<hi)
        features.append(E[:,color,mask].mean(1))
        labels.append(f"{name} freq[{lo},{hi})")
features=np.stack(features,axis=1)
# Center within each quad; scale each algebraic path vector to remove gross magnitude effects.
Q=P/np.linalg.norm(P,axis=1,keepdims=True)
print("Feature columns:",labels)
print("Signed path * filter energy association:\n",Q@features)
print("Dog unit 4 minus unit 6 association:\n",(Q[4]-Q[6])@features)
for i in [3,7,14,19,23,28,31]:
    print("conv1 channel",i,"color-basis spatial kernels:\n",K[i])
print("Per-output path-weighted filter DC:\n",Q@D["conv1_w"].sum((2,3)))
