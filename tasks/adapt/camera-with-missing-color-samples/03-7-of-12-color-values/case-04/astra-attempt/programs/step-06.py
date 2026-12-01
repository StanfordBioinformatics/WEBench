# WHY: Generate paired source/camera inputs for EXECUTE to check the folding identity.
# This computes only probe images and the specified camera transformation.
import numpy as np
D = np.load("/work/camera_inverse.npz")
T, Sigma, mu = D["T"], D["Sigma"], D["mu"]
Ta = T[D["active"]]
Q = np.linalg.qr(Sigma@Ta.T,mode="reduced")[0]
rr, cc = np.meshgrid(np.arange(32),np.arange(32),indexing="ij")
inputs=[]
for n in range(4):
    if n==0:
        variation=np.zeros((12,32,32))
    else:
        coeff=np.stack([
            np.sin((j+1)*np.pi*rr/32 + 0.4*n) *
            np.cos((1+(j+n)%4)*np.pi*cc/32 + 0.2*j)
            for j in range(7)
        ])
        variation=np.einsum("ij,jhw->ihw",Q,coeff)
        variation*=1.1/np.max(np.abs(variation))
    cells=mu[:,None,None]+variation
    x=cells.reshape(3,2,2,32,32).transpose(0,3,1,4,2).reshape(3,64,64)
    camera_cells=np.einsum("ij,jhw->ihw",T,cells)+D["offset"][:,None,None]
    y=camera_cells.reshape(3,2,2,32,32).transpose(0,3,1,4,2).reshape(3,64,64)
    inputs.extend([x,y])
inputs=np.asarray(inputs,dtype=np.float32)
np.save("/work/folding_probes.npy",inputs)
print("Saved paired probe inputs:",inputs.shape,"range:",inputs.min(),inputs.max())
print("Order: source input 0, camera input 0, source input 1, camera input 1, ...")
print("Observable-subspace identity residual:",
      np.max(np.abs(D["R"]@T@Q-Q)))
