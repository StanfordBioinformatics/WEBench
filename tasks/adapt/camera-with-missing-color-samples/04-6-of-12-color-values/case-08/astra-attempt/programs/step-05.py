# WHY: Construct two exactly reconstructable test inputs for EXECUTE.
# This applies only camera/reconstruction matrices, not neural-network layers.
import numpy as np
M=np.load("/work/moment_analysis.npz")
K=np.load("/work/correction.npz")
D=np.load("/work/source_weights.npz")
mu=M["mu"]
P=K["P"]
r,c=np.mgrid[:64,:64]
patterns=[]
patterns.append(np.zeros((3,64,64)))
patterns.append(np.stack([
    np.sin(r/8.0)+0.35*np.cos(c/5.0),
    0.65*np.sin(r/8.0)+0.45*np.cos((r+c)/10.0),
    0.5*np.sin(r/8.0)+0.6*np.cos(c/9.0)
]))
sources=[]
for raw in patterns:
    cells=raw.reshape(3,32,2,32,2).transpose(1,3,0,2,4).reshape(1024,12)
    delta=cells@P.T
    scale=min(1.0,1.25/max(np.max(np.abs(delta)),1e-12))
    cells=mu+scale*delta
    image=cells.reshape(32,32,3,2,2).transpose(2,0,3,1,4).reshape(3,64,64)
    sources.append(image)
sources=np.asarray(sources)
cameras=np.empty_like(sources)
for a in range(2):
    for b in range(2):
        pixels=(sources[:,:,a::2,b::2]+2)/4
        cameras[:,:,a::2,b::2]=4*np.einsum("kc,ncij->nkij",
            D["cam_resp"][a,b],pixels)-2
inputs=np.concatenate([sources,cameras]).astype(np.float32)
np.save("/work/verification_inputs.npy",inputs)
print("Input shape:",inputs.shape,"range:",inputs.min(),inputs.max())
print("Source image value range:",((sources+2)/4).min(),((sources+2)/4).max())
print("Compare source outputs 0,1 against candidate outputs 2,3.")
