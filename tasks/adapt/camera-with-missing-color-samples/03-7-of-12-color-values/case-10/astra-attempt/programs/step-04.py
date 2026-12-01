# WHY: Create four bounded analytic test images and their camera images for
# an EXECUTE-only smoke test. No network is evaluated here.
import numpy as np
Z = np.load("/work/source_arrays.npz")
r,c = np.meshgrid(np.linspace(0,1,64),np.linspace(0,1,64),indexing="ij")
photos = np.empty((4,3,64,64),dtype=np.float64)
photos[0] = np.array([.5,.5,.5])[:,None,None]
photos[1] = np.broadcast_to((.15+.7*c)[None],(3,64,64))
photos[2,0] = .2+.6*c
photos[2,1] = .25+.5*r
photos[2,2] = .2+.3*(r+c)
base = .48+.18*np.sin(2*np.pi*c)*np.cos(2*np.pi*r)+.08*np.cos(8*np.pi*(r+c))
photos[3,0] = base+.05*np.cos(2*np.pi*r)
photos[3,1] = base-.02
photos[3,2] = base-.08+.04*np.sin(2*np.pi*c)
camera = np.zeros_like(photos)
for a in range(2):
    for b in range(2):
        camera[:,:,a::2,b::2] = np.einsum(
            "kc,ncij->nkij", Z["cam_resp"][a,b], photos[:,:,a::2,b::2])
test = np.concatenate(((photos-.5)/.25,(camera-.5)/.25),axis=0)
np.save("/work/smoke_inputs.npy",test)
print("Input shape:",test.shape,"range:",test.min(),test.max())
print("Indices 0..3: photographs; indices 4..7: corresponding camera images.")
