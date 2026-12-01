# WHY: Prepare fixed synthetic diagnostic inputs and their camera transforms.
# This computes only image fields and the specified camera equation, not any network.
import numpy as np
R = np.load('/work/cam_resp.npy')
yy,xx = np.meshgrid(np.linspace(-1,1,64),np.linspace(-1,1,64),indexing='ij')
p = np.empty((4,3,64,64),dtype=np.float64)
p[0] = 0.5
p[1] = np.array([0.65,0.40,0.30])[:,None,None]
p[2,0] = 0.50+0.25*xx
p[2,1] = 0.45+0.20*yy
p[2,2] = 0.40+0.15*xx-0.10*yy
lum = 0.5+0.18*np.sin(9*xx)*np.cos(7*yy)+0.10*np.sin(17*(xx+yy))
p[3] = lum[None]+np.array([0.06,0,-0.05])[:,None,None]
assert p.min()>=0 and p.max()<=1
y = np.zeros_like(p)
for a in range(2):
    for b in range(2):
        y[:,:,a::2,b::2] = np.einsum('kc,nchw->nkhw',R[a,b],p[:,:,a::2,b::2])
np.save('/work/diagnostic_inputs.npy',4*np.concatenate([p,y],axis=0)-2)
print("Saved eight inputs: four original fields, followed by their four camera images.")
