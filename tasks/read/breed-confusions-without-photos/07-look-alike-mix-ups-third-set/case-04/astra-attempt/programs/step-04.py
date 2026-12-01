# WHY: Compare class-relative colour and spatial-frequency descriptors derived solely from weights.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
P=np.load("/work/path_summaries.npz")
C=np.asarray(W["conv1_w"])
rgb=P["rgb"]
features=np.column_stack([
    rgb.sum(1)/np.sqrt(3),
    (rgb[:,0]-rgb[:,2])/np.sqrt(2),
    (rgb[:,0]+rgb[:,2]-2*rgb[:,1])/np.sqrt(6),
    P["tex"],P["color"],
    np.sqrt((C.sum(axis=1)**2).sum((1,2))),
])
print("Descriptors: luminance DC, red-blue DC, magenta-green DC, luminance texture, chroma, luminance energy")
for mode in ["signed","centered","energy","backward_positive"]:
    z=P[mode]
    print(mode,np.round(z@features,3))
    print("within-cat differences vs cat mean")
    zz=z[[0,3,5,6]]; zz=zz-zz.mean(0)
    print(zz@features)
    print("within-dog differences vs dog mean")
    zz=z[[1,2,4,7]]; zz=zz-zz.mean(0)
    print(zz@features)
print("class by channel centered paths\n",P["centered"])
# Directional and frequency energy in first-layer filters; no image is evaluated.
F=np.fft.fft2(C,s=(32,32),axes=(-2,-1))
f=np.fft.fftfreq(32)
fy,fx=np.meshgrid(f,f,indexing="ij")
rad=np.sqrt(fx*fx+fy*fy)
en=(abs(F)**2).sum(1)
spec=np.column_stack([en[:,(rad>=lo)&(rad<hi)].mean(1) for lo,hi in [(0,.10),(.10,.22),(.22,.35),(.35,.51)]])
print("First-filter spectral energies by class (bands low to high)")
for mode in ["signed","centered","energy"]:
    print(mode,P[mode]@spec)
# Head geometry restricted to each quad, removing the common cat/dog direction.
for q in [[0,3,5,6],[1,2,4,7]]:
    print("\nQUAD",q)
    for name,V in [("fc2",np.asarray(W["fc2_w"])),("head product",np.asarray(W["fc2_w"])@np.asarray(W["fc1_w"]))]:
        v=V[q]-V[q].mean(0)
        gram=v@v.T
        print(name,"cosine\n",gram/np.sqrt(np.outer(np.diag(gram),np.diag(gram))))
        print("distances\n",np.sqrt(np.maximum(np.diag(gram)[:,None]+np.diag(gram)[None,:]-2*gram,0)))
