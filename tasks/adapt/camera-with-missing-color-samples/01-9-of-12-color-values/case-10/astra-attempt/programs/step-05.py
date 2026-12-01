# WHY: Create deterministic probes, their camera images, and their linear reconstructions for an EXECUTE-only implementation check.
import numpy as np
T=np.load("/work/reconstruction.npz")
A,D,b,d=T["A"],T["D"],T["offset"],T["d"]
u,v=np.meshgrid(np.linspace(0,1,64),np.linspace(0,1,64),indexing="ij")
p=np.empty((4,3,64,64),dtype=np.float64)
p[0]=np.array([0.30,0.50,0.70])[:,None,None]
p[1]=np.stack([0.15+0.65*u,0.20+0.55*v,0.25+0.45*(u+v)/2])
p[2]=np.stack([
    0.50+0.25*np.sin(2*np.pi*u)*np.cos(2*np.pi*v),
    0.45+0.25*np.sin(2*np.pi*(u+v)),
    0.40+0.20*np.cos(4*np.pi*u)*np.sin(2*np.pi*v)])
checker=((np.floor(u*7)+np.floor(v*9))%2)
p[3]=np.stack([0.2+0.6*checker,0.6-0.25*checker,0.3+0.2*(u>v)])
x=4*p-2
def blocks(x):
    return x.reshape(x.shape[0],3,32,2,32,2).transpose(0,1,3,5,2,4).reshape(x.shape[0],12,32,32)
def images(t):
    return t.reshape(t.shape[0],3,2,2,32,32).transpose(0,1,4,2,5,3).reshape(t.shape[0],3,64,64)
xb=blocks(x)
yb=np.einsum("ij,njhw->nihw",A,xb)+b[None,:,None,None]
reconb=np.einsum("ij,njhw->nihw",D,yb)+d[None,:,None,None]
y=images(yb)
xr=images(reconb)
source_inputs=np.concatenate([x,xr],axis=0)
np.save("/work/probe_source.npy",source_inputs)
np.save("/work/probe_camera.npy",y)
print("Source input order: 4 original probes, then their 4 reconstructions.")
print("Camera input order: matching 4 camera probes.")
print("Maximum standardized input magnitude:",max(np.max(abs(source_inputs)),np.max(abs(y))))
print("Pixel reconstruction RMS per probe:",np.sqrt(np.mean(((xr-x)/4)**2,axis=(1,2,3))))
