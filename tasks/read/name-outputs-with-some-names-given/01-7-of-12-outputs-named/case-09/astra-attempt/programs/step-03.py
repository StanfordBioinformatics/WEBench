# WHY: Trace weight-derived class directions through channel-summed convolution weights.
# These are parameter products, not forward passes or activation estimates for an input.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=np.asarray(W["fc2_w"])
B=np.asarray(W["fc1_w"])
M={}
for l in [1,2,3,5,6]:
    M[l]=np.asarray(W[f"conv{l}_w"]).sum(axis=(2,3))
M[4]=np.eye(96)
v=np.asarray(W["conv4_w"]).sum(axis=(2,3))
for gr in range(4): M[4][gr*24:(gr+1)*24,gr*24:(gr+1)*24]+=v[gr*24:(gr+1)*24]
unknown=[5,6,7,8,11]
def cos(X):
    X=X-X.mean(axis=0)
    return (X@X.T)/np.maximum(np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1)),1e-20)
allout={}
for mode in ["signed","positive","positive_head"]:
    D=F-F.mean(0)
    if mode=="positive_head": D=np.maximum(D,0)
    D=D@B
    for l in [6,5,4,3,2,1]:
        if mode!="signed": D=np.maximum(D,0)
        D=D@M[l]
        allout[f"{mode}_l{l}"]=D.copy()
        if l>=2:
            print(mode, "through",l,"unknown similarities to units 0..11")
            print(cos(D)[unknown])
        else:
            print(mode,"RGB directions (unit rows)")
            print(D)
            print("RGB directions centered across units")
            print(D-D.mean(0))
print("First-layer filter sums and biases")
A=np.asarray(W["conv1_w"])
for c in range(32):
    print(c, "rgb",A[c].sum((1,2)).round(3), "norm",np.linalg.norm(A[c]).round(3),"bias",round(float(W["conv1_b"][c]),3))
np.savez("/work/path_products.npz",**allout)
