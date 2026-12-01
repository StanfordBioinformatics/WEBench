# WHY: Prepare synthetic inputs for an algebraic equivalence test only.
# This computes camera images and an input-space affine reconstruction, not network layers.
import numpy as np
d=np.load("/work/adaptation_design.npz")
A,mu,M=[d[k] for k in ("A","mu","M")]
camera_mean=d["camera_mean"]
rng=np.random.default_rng(61026)
p=np.empty((4,3,64,64),dtype=np.float64)
p[0]=rng.uniform(0,1,(3,64,64))
p[1]=np.array([0.25,0.55,0.75])[:,None,None]
yy,xx=np.meshgrid(np.linspace(0,1,64),np.linspace(0,1,64),indexing="ij")
p[2]=np.stack([xx,yy,0.25+0.5*xx*yy])
p[3]=np.stack([0.5+0.35*np.sin(7*xx+2*yy),
               0.5+0.3*np.cos(4*xx-5*yy),
               0.5+0.35*np.sin(3*xx+6*yy)])
y=np.zeros_like(p)
for a in range(2):
    for b in range(2):
        y[:,:,a::2,b::2]=np.einsum("kc,nchw->nkhw",
                                  W["cam_resp"][a,b],p[:,:,a::2,b::2])
camera_x=4*y-2
z=camera_x[:,0].reshape(4,32,2,32,2).transpose(0,1,3,2,4).reshape(4,32,32,4)
recon_cells=mu+np.einsum("ij,nhwj->nhwi",A,z-camera_mean)
recon_x=recon_cells.reshape(4,32,32,3,2,2).transpose(0,3,1,4,2,5).reshape(4,3,64,64)
inputs=np.concatenate([camera_x,recon_x],axis=0).astype(np.float32)
np.save("/work/algebra_inputs.npy",inputs)
print("Test input shape:",inputs.shape)
print("Input range:",inputs.min(),inputs.max())
print("Compare answer rows 0:4 with reference rows 4:8.")
