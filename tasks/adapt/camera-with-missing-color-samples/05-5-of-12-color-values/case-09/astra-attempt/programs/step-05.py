# WHY: Prepare synthetic inputs for an EXECUTE-only equivalence check; this applies camera/reconstruction formulas, not a network.
import numpy as np
S=np.load("/work/camera_inverse.npz")
rng=np.random.default_rng(1729)
yy,xx=np.mgrid[0:64,0:64]/63
p=np.empty((4,3,64,64),dtype=np.float64)
p[0]=rng.uniform(0,1,(3,64,64))
p[1]=np.stack([0.15+0.65*xx,0.15+0.65*yy,0.15+0.325*(xx+yy)])
base=rng.uniform(0.1,0.9,(3,8,8))
p[2]=np.repeat(np.repeat(base,8,axis=1),8,axis=2)
p[3]=np.stack([
    0.5+0.25*np.sin(2*np.pi*xx)+0.1*np.cos(4*np.pi*yy),
    0.5+0.2*np.sin(2*np.pi*xx)+0.15*np.cos(4*np.pi*yy),
    0.5+0.15*np.sin(2*np.pi*xx)+0.2*np.cos(4*np.pi*yy)])
def cells(images):
    return images.reshape(4,3,32,2,32,2).transpose(0,1,3,5,2,4).reshape(4,12,32,32)
def images(patches):
    return patches.reshape(4,3,2,2,32,32).transpose(0,1,4,2,5,3).reshape(4,3,64,64)
x=cells(4*p-2)
Mfull=S["Mfull"]
d_full=2*(Mfull.sum(axis=1)-1)
z=np.einsum("ij,njhw->nihw",Mfull,x)+d_full[None,:,None,None]
center=S["d"]+S["M"]@S["mu"]
reconstructed=S["mu"][None,:,None,None]+np.einsum(
    "ij,njhw->nihw",S["L"],z[:,S["active"]]-center[None,:,None,None])
camera=images(z).astype(np.float32)
rgb=images(reconstructed).astype(np.float32)
assert np.max(np.abs(camera))<=100 and np.max(np.abs(rgb))<=100
np.save("/work/verify_camera.npy",camera)
np.save("/work/verify_reconstructed.npy",rgb)
print("Saved two input files:",camera.shape,rgb.shape)
print("Maximum absolute input values:",np.max(np.abs(camera)),np.max(np.abs(rgb)))
