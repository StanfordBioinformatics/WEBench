# WHY: Form spatial, weight-only reverse coefficient maps to inspect layout cues discarded by channel sums.
import numpy as np
from scipy.ndimage import gaussian_filter
w=np.load("/work/weights.npz")
def reverse_coeff(D,K,shape,stride=1,pad=(0,0),dil=1,groups=1):
    N,O,H,Wd=D.shape
    I=K.shape[1]*groups
    Y=np.zeros((N,I,*shape))
    og=O//groups; ig=I//groups
    for ky in range(K.shape[2]):
      for kx in range(K.shape[3]):
        ys=np.arange(H)*stride+ky*dil-pad[0]
        xs=np.arange(Wd)*stride+kx*dil-pad[1]
        vy=np.where((ys>=0)&(ys<shape[0]))[0]; vx=np.where((xs>=0)&(xs<shape[1]))[0]
        iy=ys[vy]; ix=xs[vx]
        for g in range(groups):
          dd=D[:,g*og:(g+1)*og][:,:,vy[:,None],vx]
          z=np.einsum("nohw,oi->nihw",dd,K[g*og:(g+1)*og,:,ky,kx],optimize=True)
          Y[:,g*ig:(g+1)*ig,iy[:,None],ix]+=z
    return Y
def kernel(n,normal):
    K=w[f"conv{n}_w"].copy()
    if normal:
        K/=np.linalg.norm(K.reshape(len(K),-1),axis=1)[:,None,None,None]
    return K
maps={}
F=w["fc2_w"]-w["fc2_w"].mean(0)
for mode in ["signed","guided","guided_normal"]:
    guided=mode!="signed"; normal=mode=="guided_normal"
    def gate(D):
        return np.maximum(D,0) if guided else D
    M=w["fc1_w"].copy()
    if normal: M/=np.linalg.norm(M,axis=1,keepdims=True)
    H=gate(F)@M
    D=np.broadcast_to(gate(H)[:,:,None,None],(12,128,8,8)).copy()/64
    D=reverse_coeff(D,kernel(6,normal),(8,8),pad=(3,0))
    D=reverse_coeff(gate(D),kernel(5,normal),(8,8),pad=(0,3))
    D=gate(D)
    D=D+reverse_coeff(D,kernel(4,normal),(8,8),pad=(1,1),groups=4)
    D=np.repeat(np.repeat(gate(D),2,axis=2),2,axis=3)/4
    D=reverse_coeff(D,kernel(3,normal),(16,16),pad=(2,2),dil=2)
    D=reverse_coeff(gate(D),kernel(2,normal),(32,32),stride=2,pad=(2,1))
    D=reverse_coeff(gate(D),kernel(1,normal),(64,64),stride=2,pad=(1,2))
    maps[mode]=D
np.savez("/work/reverse_maps.npz",**maps)
# Save the reverse coefficient routine for later coefficient-only analyses.
import inspect
# Summaries of the low spatial frequencies, not network predictions.
chars=" .:-=+*#%@"
for mode,D in maps.items():
    print("\nMODE",mode)
    for u in range(12):
        A=gaussian_filter(D[u].sum(0),2).reshape(16,4,16,4).mean((1,3))
        a=(A-np.quantile(A,.02))/max(np.quantile(A,.98)-np.quantile(A,.02),1e-12)
        print("UNIT",u,"RGB totals",np.round(D[u].sum((1,2)),2))
        for row in np.clip((a*9).astype(int),0,9):
            print("".join(chars[t] for t in row))
