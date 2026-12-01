# WHY: Prepare synthetic inputs solely for an implementation smoke test.
# Camera application and RGB reconstruction are input preprocessing, not
# evaluation of any network layer.
import numpy as np
Z=np.load("/work/source_weights.npz")
P=np.load("/work/projection.npz")
yy,xx=np.mgrid[:64,:64]
photos=np.empty((2,3,64,64),dtype=np.float64)
photos[0]=np.array([0.55,0.43,0.32])[:,None,None]
photos[1,0]=0.5+0.30*np.sin(2*np.pi*xx/37)*np.cos(2*np.pi*yy/51)
photos[1,1]=0.5+0.25*np.sin(2*np.pi*(xx+yy)/57)
photos[1,2]=0.5+0.28*np.cos(2*np.pi*yy/43)

camera=np.zeros_like(photos)
for a in range(2):
    for b in range(2):
        camera[:,:,a::2,b::2]=np.einsum(
            "kc,nchw->nkhw",Z["cam_resp"][a,b],photos[:,:,a::2,b::2])
camera_std=4*camera-2
mu=np.repeat(P["mu"],4)
A=P["camera"]; T=P["projection"]
qmean=A@mu+2*(A.sum(axis=1)-1)
offset=mu-T@qmean
q=np.stack([camera_std[:,0,a::2,b::2]
            for a in range(2) for b in range(2)],axis=1)
recon_cells=np.einsum("is,nshw->nihw",T,q)+offset[None,:,None,None]
recon=np.empty_like(photos)
for c in range(3):
    for a in range(2):
        for b in range(2):
            recon[:,c,a::2,b::2]=recon_cells[:,c*4+a*2+b]
inputs=np.stack([recon[0],camera_std[0],recon[1],camera_std[1]])
np.save("/work/smoke_inputs.npy",inputs)
print("Input shape:",inputs.shape,"maximum magnitude:",np.abs(inputs).max())
