# WHY: Form quadratic filter-energy descriptors from conv1 weights and weight-derived label directions; no image is evaluated.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
k=W["conv1_w"]
n=48
F=np.fft.fft2(k,s=(n,n),axes=(-2,-1))
fy,fx=np.meshgrid(np.fft.fftfreq(n),np.fft.fftfreq(n),indexing="ij")
r=np.sqrt(fx*fx+fy*fy)
colors=np.array([[1,1,1],[1,-1,0],[-.5,-.5,1]],float)
colors/=np.linalg.norm(colors,axis=1,keepdims=True)
energy=np.abs(np.einsum("icxy,dc->idxy",F,colors))**2
bands=[r<.12,(r>=.12)&(r<.25),(r>=.25)&(r<.4),r>=.4]
desc=[]; names=[]
for c,cname in enumerate(["luminance","red-green","blue-yellow"]):
    for j,mask in enumerate(bands):
        desc.append(energy[:,c,mask].mean(axis=1))
        names.append(cname+f"_band{j}")
desc=np.array(desc).T
sig=np.linalg.norm(k.reshape(32,-1),axis=1)
curvature=np.exp(-.5*(W["conv1_b"]/sig)**2)/sig
desc=desc*curvature[:,None]
# Column-centering removes the common average-filter component.
desc-=desc.mean(axis=0)
desc/=np.maximum(np.linalg.norm(desc,axis=0,keepdims=True),1e-12)
print("Columns:",names)
for method in ["signed","positive_centered"]:
    z=np.load(f"/work/conv1_path_{method}.npy")
    print(method)
    print(z@desc)
    contrast=np.array([-1,-1,1,1,1,-1,1,-1],float)
    print("Proposed cat-minus-dog descriptor:", contrast@(z@desc))
