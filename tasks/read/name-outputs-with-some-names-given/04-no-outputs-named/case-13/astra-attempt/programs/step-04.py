# WHY: Backproject directions derived from output weights through transposed weight operators.
# No image is supplied to the network and no forward activation or logit is computed.
import numpy as np
from scipy.ndimage import gaussian_filter
np.set_printoptions(precision=2,suppress=True,linewidth=180)
def transpose_coeff(D,K,inshape,stride=1,pad=(0,0),dilation=1,groups=1):
    B,O,OH,OW=D.shape
    I,IH,IW=inshape
    _,Ig,KH,KW=K.shape
    R=np.zeros((B,I,IH,IW))
    Og=O//groups
    for y in range(KH):
        iy=np.arange(OH)*stride-pad[0]+y*dilation
        vy=np.flatnonzero((iy>=0)&(iy<IH))
        for x in range(KW):
            ix=np.arange(OW)*stride-pad[1]+x*dilation
            vx=np.flatnonzero((ix>=0)&(ix<IW))
            for g in range(groups):
                block=D[:,g*Og:(g+1)*Og][:,:,vy[:,None],vx]
                Q=np.einsum("bohw,oi->bihw",block,K[g*Og:(g+1)*Og,:,y,x],optimize=True)
                R[:,g*Ig:(g+1)*Ig,iy[vy,None],ix[vx]]+=Q
    return R
def normalize(K):
    return K/(np.linalg.norm(K.reshape(len(K),-1),axis=1)[:,None,None,None]+1e-12)
F=np.array(W["fc2_w"]); F=F-F.mean(0)
H=np.array(W["fc1_w"])
A=F@H
A=np.maximum(A,0)
results={}
for kind in ["central","uniform"]:
    D=np.zeros((12,128,8,8))
    if kind=="central": D[:,:,3:5,3:5]=A[:,:,None,None]/4
    else: D[:]=A[:,:,None,None]/64
    for l in [6,5]:
        D=transpose_coeff(D,normalize(np.array(W[f"conv{l}_w"])),
                          (128 if l==6 else 96,8,8),
                          pad=(3,0) if l==6 else (0,3))
        D=np.maximum(D,0)
    D=D+transpose_coeff(D,normalize(np.array(W["conv4_w"])),(96,8,8),pad=(1,1),groups=4)
    D=np.maximum(D,0)
    D=np.repeat(np.repeat(D,2,axis=2),2,axis=3)/4
    D=transpose_coeff(D,normalize(np.array(W["conv3_w"])),(64,16,16),pad=(2,2),dilation=2)
    D=np.maximum(D,0)
    D=transpose_coeff(D,normalize(np.array(W["conv2_w"])),(32,32,32),stride=2,pad=(2,1))
    D=np.maximum(D,0)
    records=D
    D=transpose_coeff(D,normalize(np.array(W["conv1_w"])),(3,64,64),stride=2,pad=(1,2))
    results[kind]=D
    print("\n",kind,"RGB coefficient sums (relative)")
    means=D.mean((2,3)); means/=np.linalg.norm(means,axis=1,keepdims=True)
    print(means)
    print("conv1 direction totals, top channels")
    print(np.argsort(records.sum((2,3)),axis=1)[:,-6:][:,::-1])
np.savez("/work/backprojections.npz",**results)
# Save the pure coefficient-operator code for later weight-only analyses.
import inspect
# The next blocks can reproduce operators from a small separately written module if needed.
chars=" .:-=+*#%@"
D=results["central"]
D=D-D.mean(0,keepdims=True)
for u in range(12):
    Y=gaussian_filter(D[u].mean(0),1.2)[::2,::2]
    scale=np.quantile(np.abs(Y),0.97)+1e-12
    ids=np.clip(((Y/scale+1)*4.5).astype(int),0,9)
    print("\nUNIT",u,"contrastive luminance coefficients")
    for row in ids: print("".join(chars[i] for i in row))
