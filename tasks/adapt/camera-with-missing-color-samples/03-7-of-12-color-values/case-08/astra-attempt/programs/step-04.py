# WHY: Prepare algebraic verification inputs in the reconstruction's exact
# subspace. This performs only input construction and camera arithmetic.
import numpy as np
D = np.load("/work/reconstruction.npz")
M,R,mu = D["M"],D["R"],D["mu"]
P = R@M
rr,cc = np.meshgrid(np.arange(32),np.arange(32),indexing="ij")
base = np.empty((4,12,32,32))
for n in range(4):
    for j in range(12):
        base[n,j] = (
            np.sin((rr+.3*j)*(n+1)*.13)
            + .7*np.cos((cc-.2*j)*(n+2)*.09)
            + .3*np.sin((rr+cc+j)*.21)
        )
delta = np.einsum("ij,njhw->nihw",P,base)
delta *= 1.4/np.max(np.abs(delta),axis=(1,2,3),keepdims=True)
patches = mu[None,:,None,None] + delta
d = 2*(M@np.ones(12)-np.ones(12))
camera = np.einsum("ij,njhw->nihw",M,patches)+d[None,:,None,None]
def assemble(z):
    return z.reshape(4,3,2,2,32,32).transpose(0,1,4,2,5,3).reshape(4,3,64,64)
inputs = np.concatenate([assemble(patches),assemble(camera)],axis=0)
np.save("/work/algebra_check_inputs.npy",inputs)
print("Source input range:",patches.min(),patches.max())
print("Camera input range:",camera.min(),camera.max())
print("Projector idempotence error:",np.max(np.abs(P@P-P)))
print("Saved source inputs 0:4 and corresponding camera inputs 4:8.")
