# WHY: Generate algebraic test inputs and their camera images; this computes
# only pixel-space transformations, not any network layer or activation.
import numpy as np
D = np.load("/work/camera_design.npz")
M,K,d,mu = D["M"],D["K"],D["d"],D["mu"]
P = K@M
rng = np.random.default_rng(271828)
r,c = np.mgrid[:64,:64]
raw = []
for j in range(4):
    img = np.stack([
        np.sin((r*(j+1)+c*(k+1))*np.pi/32 + k*0.7)
        + 0.35*np.cos((c*(j+2)-r*(k+1))*np.pi/23)
        for k in range(3)
    ])
    if j==3:
        img += 0.3*rng.standard_normal(img.shape)
    raw.append(img)
raw = np.stack(raw)
cells = raw.reshape(4,3,32,2,32,2).transpose(0,1,3,5,2,4).reshape(4,12,1024)
dev = np.einsum("ij,njq->niq",P,cells)
dev *= (1.5/np.max(np.abs(dev),axis=(1,2)))[:,None,None]
xcells = mu[None,:,None]+dev
zcells = np.einsum("ij,njq->niq",M,xcells)+d[None,:,None]
def unpack(t):
    return t.reshape(4,3,2,2,32,32).transpose(0,1,4,2,5,3).reshape(4,3,64,64)
xs,zs=unpack(xcells),unpack(zcells)
inputs=np.empty((8,3,64,64),dtype=np.float64)
inputs[0::2]=xs
inputs[1::2]=zs
np.save("/work/algebraic_test_inputs.npy",inputs)
print("Inputs: even indices are photographs; following odd indices are their camera images.")
print("Photograph range [0,1]:",((xs+2)/4).min(),((xs+2)/4).max())
print("Camera range:",((zs+2)/4).min(),((zs+2)/4).max())
print("Pixel-space exact-subspace residual:",
      np.max(np.abs(np.einsum("ij,njq->niq",np.eye(12)-P,dev))))
