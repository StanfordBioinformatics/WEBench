# WHY: Generate synthetic test inputs and their camera/reconstructed versions
# to verify algebraic folding through EXECUTE. This code does not run a network.
import numpy as np
S=np.load("/work/source_arrays.npz")
D=np.load("/work/camera_design.npz")
r,c=np.mgrid[0:64,0:64]
imgs=[]
imgs.append(np.broadcast_to(np.array([.23,.52,.71])[:,None,None],(3,64,64)).copy())
base=.48+.18*np.sin(r/7)+.12*np.cos(c/9)
imgs.append(np.stack([
    base+.06*np.cos((r+c)/13),
    base+.04*np.sin(c/11),
    base-.07*np.cos(r/15)
]))
imgs.append(np.stack([
    .2+.5*(r>c),
    .25+.4*(r+c>63),
    .3+.3*((r//8+c//8)%2)
]))
rng=np.random.default_rng(731)
lum=.5+.12*np.sin(r/3)*np.cos(c/5)+.08*rng.uniform(-1,1,(64,64))
imgs.append(np.stack([lum+.07,lum,lum-.05]))
inputs=[]
for p in imgs:
    p=np.clip(p,0,1)
    y=np.zeros_like(p)
    for a in range(2):
        for b in range(2):
            y[:,a::2,b::2]=np.einsum("kc,chw->khw",S["cam_resp"][a,b],p[:,a::2,b::2])
    z=4*y-2
    cells=z.reshape(3,32,2,32,2).transpose(1,3,0,2,4).reshape(1024,12)
    restored=cells@D["P"].T+D["offset"]
    xhat=restored.reshape(32,32,3,2,2).transpose(2,0,3,1,4).reshape(3,64,64)
    inputs.extend([xhat,z])
inputs=np.asarray(inputs,dtype=np.float64)
np.save("/work/folding_test_inputs.npy",inputs)
print("Saved input shape:",inputs.shape)
print("Maximum input magnitude:",np.max(np.abs(inputs)))
print("For each pair, compare source on even index against answer on odd index.")
