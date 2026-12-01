# WHY: Trace weight-derived class directions backward through channel-summed kernels.
# These are algebraic filter summaries, not outputs or gradients at any image.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=W["fc2_w"]-W["fc2_w"].mean(0)
K={i:W[f"conv{i}_w"].sum((2,3)) for i in range(1,7)}
K4=np.zeros((96,96))
for g in range(4): K4[g*24:(g+1)*24,g*24:(g+1)*24]=K[4][g*24:(g+1)*24]
def trace(mode):
    def proj(R):
        if mode=="positive": return np.maximum(R,0)
        if mode=="centerpositive": return np.maximum(R-R.mean(0),0)
        return R
    D=proj(F)@W["fc1_w"]
    ds={}
    for i in [6,5,4,3,2,1]:
        D=proj(D)
        ds[i]=D.copy()
        D=D@(np.eye(96)+K4 if i==4 else K[i])
        D=D/(np.linalg.norm(D,axis=1,keepdims=True)+1e-20)
    return D,ds
allout={}
for mode in ["signed","positive","centerpositive"]:
    D,ds=trace(mode)
    print(mode,"RGB direction\n",D)
    print("first-layer channel direction\n",ds[1])
    allout[mode]=ds[1]
print("conv1 RGB DC\n", K[1])
print("conv1 per-color energies\n",np.linalg.norm(W["conv1_w"],axis=(2,3)))
np.savez("/work/channel_directions.npz",**allout)
