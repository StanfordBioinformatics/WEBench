# WHY: Construct a synthetic camera/reconstruction input pair for a fixed-candidate implementation check.
import numpy as np
S=np.load("/work/source_arrays.npz")
I=np.load("/work/camera_inverse.npz")
r,c=np.mgrid[0:64,0:64]
p=np.stack([
    .5+.22*np.sin(.13*r+.07*c),
    .5+.20*np.cos(.11*r-.09*c),
    .5+.18*np.sin(.05*r+.17*c+.4)
])
y=np.empty_like(p)
for a in range(2):
    for b in range(2):
        y[:,a::2,b::2]=np.einsum("kc,chw->khw",S["cam_resp"][a,b],p[:,a::2,b::2])
xcam=4*y-2
patches=xcam.reshape(3,32,2,32,2).transpose(1,3,0,2,4).reshape(1024,12)
reconstructed=patches@I["K"].T+I["offset"]
xrec=reconstructed.reshape(32,32,3,2,2).transpose(2,0,3,1,4).reshape(3,64,64)
np.save("/work/folding_probe.npy",np.stack([xrec,xcam]).astype(np.float32))
print("input order: reconstructed image, camera image")
print("input range",min(xrec.min(),xcam.min()),max(xrec.max(),xcam.max()))
