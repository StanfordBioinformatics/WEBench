# WHY: Prepare synthetic pixel-space probes in the decoder's reconstructable affine subspace.
# Only camera and decoder algebra is applied here; networks will run exclusively through EXECUTE.
import numpy as np
Z = np.load("/work/decoder.npz")
M, D = Z["M"], Z["decoder"]
mu = np.load("/work/weight_moments.npz")["mean"]
R = np.load("/work/cam_resp.npy")
P = D@M
q = mu-P@mu
rows, cols = np.meshgrid(np.arange(64),np.arange(64),indexing="ij")
inputs = []
ranges = []
for freq in [1,3,7,13]:
    phase = 2*np.pi*freq/64
    p0 = np.stack([
        0.49+0.15*np.sin(phase*cols)+0.06*np.cos(phase*rows),
        0.45+0.13*np.sin(phase*(cols+rows)+0.4),
        0.42+0.11*np.cos(phase*rows-0.2)+0.05*np.sin(phase*cols)
    ])
    x0 = 4*p0-2
    patches = x0.reshape(3,32,2,32,2).transpose(1,3,0,2,4).reshape(-1,12)
    patches = patches@P.T+q
    x = patches.reshape(32,32,3,2,2).transpose(2,0,3,1,4).reshape(3,64,64)
    p = (x+2)/4
    assert p.min()>=0 and p.max()<=1
    y = np.empty_like(p)
    for a in range(2):
        for b in range(2):
            y[:,a::2,b::2] = np.einsum("kc,cij->kij",R[a,b],p[:,a::2,b::2])
    inputs.extend([x,4*y-2])
    ranges.append((float(p.min()),float(p.max())))
np.save("/work/folding_probes.npy",np.asarray(inputs,dtype=np.float64))
print("saved 8 inputs: photo0, camera0, ..., photo3, camera3")
print("pixel ranges",ranges)
print("projection idempotence error",np.max(np.abs(P@P-P)))
print("affine projection consistency error",np.max(np.abs(P@q)))
