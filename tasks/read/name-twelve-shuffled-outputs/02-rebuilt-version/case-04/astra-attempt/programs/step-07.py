# WHY: Compute Fourier and color-covariance descriptors of weight tensors and combine them with reverse weight directions.
import numpy as np
A=np.load("/work/weights_copy.npz")
R=np.load("/work/reverse_descriptors.npz")
K=A["conv1_w"]
np.set_printoptions(precision=3,suppress=True,linewidth=220)
# Orthogonal color coordinates: luminance, red-versus-blue, green-versus-magenta.
B=np.array([[1,1,1],[1,0,-1],[-1,2,-1]],float)
B/=np.linalg.norm(B,axis=1,keepdims=True)
Kb=np.einsum("ac,ocij->oaij",B,K)
H=np.fft.fft2(Kb,s=(32,32),axes=(-2,-1))
fy=np.fft.fftfreq(32)[:,None];fx=np.fft.fftfreq(32)[None,:]
rad=np.sqrt(fy*fy+fx*fx)
bands=[(rad<.10),((rad>=.10)&(rad<.25)),((rad>=.25)&(rad<.4)),(rad>=.4)]
features=[];labels=[]
for c,cn in enumerate(["lum","redblue","green"]):
    for i,mask in enumerate(bands):
        features.append(np.sqrt((abs(H[:,c])**2)[:,mask].mean(axis=1)))
        labels.append(cn+str(i))
features=np.stack(features,axis=1)
# Preserve signs of the linear class-direction coefficients.
V=R["linear"]
desc=V@features
desc=(desc-desc.mean(axis=0))/(desc.std(axis=0)+1e-15)
print("Descriptor labels:",labels)
print("Standardized signed-path Fourier descriptors:\n",desc)
C=K.sum(axis=(2,3))
Q=np.einsum("ui,ic,id->ucd",V,C,C)
print("DC-color quadratic forms in luminance/redblue/green basis:")
QB=np.einsum("ac,ucd,bd->uab",B,Q,B)
scale=np.sqrt((QB**2).mean())
for u in range(12):print(u,np.round(QB[u]/scale,3))
# Separate dominant low-rank effects from smaller class contrasts.
U,s,VT=np.linalg.svd(V,full_matrices=False)
print("First-layer reverse-direction singular values:",np.round(s,3))
print("Class coordinates:",np.round(U[:,:6]*s[:6],3))
print("Raw fc2 singular coordinates:")
U,s,VT=np.linalg.svd(A["fc2_w"]-A["fc2_w"].mean(axis=0),full_matrices=False)
print(np.round(U[:,:6]*s[:6],3))
np.savez("/work/weight_spectral_descriptors.npz",features=features,desc=desc,Q=QB)
