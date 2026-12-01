# WHY: Measure Fourier and colour structure of the weight tensors only; no images or network evaluations.
import numpy as np
w=np.array(W["conv1_w"])
U=np.array([[1,1,1],[1,-1,0],[1,1,-2]],dtype=float)
U/=np.linalg.norm(U,axis=1)[:,None]
wu=np.einsum("kc,ocuv->okuv",U,w)
np.set_printoptions(precision=3,suppress=True,linewidth=160)
print("Luminance/chromatic spatial energy per filter:")
print(np.sum(wu**2,axis=(2,3)))
print("Luminance/chromatic DC per filter:")
print(wu.sum(axis=(2,3)))
# Frequency responses at explicitly specified frequencies, not network responses.
y,x=np.meshgrid(np.arange(-1,2),np.arange(-2,3),indexing="ij")
for f in [0,.015625,.03125,.0625,.125,.1875,.25,.375,.5]:
    vals=[]
    for angle in [0,np.pi/4,np.pi/2]:
        basis=np.exp(-2j*np.pi*f*(np.cos(angle)*x+np.sin(angle)*y))
        H=np.einsum("okuv,uv->ok",wu,basis)
        vals.append(np.sum(np.abs(H)**2,axis=0))
    print("frequency",f,"frame spectral energy (horizontal,diagonal,vertical):",np.array(vals))
v=np.array(W["conv2_w"])
print("conv2 spatial energy")
print(np.sum(v*v,axis=(0,1)))
print("conv2 horizontal coefficient correlations by offset:")
for d in [0,1,2]:
    print(d, np.sum(v[:,:,:,:3-d]*v[:,:,:,d:]))
