# WHY: Test robustness of signed colour-weight products to predeclared,
# input-independent bias/norm scalings. No source activations are evaluated.
import numpy as np
from scipy.special import ndtr
np.set_printoptions(precision=3,suppress=True,linewidth=180)
a=np.array(W["fc2_w"]);a-=a.mean(axis=0)
K={i:np.array(W[f"conv{i}_w"]).sum(axis=(2,3)) for i in range(1,7)}
B4=np.zeros((96,96))
for g in range(4):
    B4[g*24:(g+1)*24,g*24:(g+1)*24]=K[4][g*24:(g+1)*24]
norms={i:np.linalg.norm(np.array(W[f"conv{i}_w"]).reshape(len(W[f"conv{i}_b"]),-1),axis=1) for i in range(1,7)}
records={}
for scale in [.25,.5,1.,2.,4.]:
    gates={i:ndtr(np.array(W[f"conv{i}_b"])/(scale*norms[i])) for i in range(1,7)}
    for rect in [False,True]:
        d=a@W["fc1_w"]
        if rect:d=np.maximum(d,0)
        for i in [6,5,4,3,2]:
            d=d*gates[i][None,:]
            d=d@(np.eye(96)+B4 if i==4 else K[i])
            if rect:d=np.maximum(d,0)
            d/=np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-20)
        d*=gates[1][None,:]
        rgb=d@K[1]
        # Orthogonal colour coordinates: luminance, red-green, yellow-blue.
        basis=np.array([[1,1,1],[1,-1,0],[1,1,-2]],float)
        basis/=np.linalg.norm(basis,axis=1,keepdims=True)
        z=rgb@basis.T
        z=(z-z.mean(axis=0))/np.maximum(z.std(axis=0),1e-20)
        tag=f"{scale}_{rect}"
        records[tag]=z
        print("scale",scale,"rectified-backward",rect,"[light, red-green, yellow-blue]:\n",z)
np.savez("/work/bias_scaled_profiles.npz",**records)
