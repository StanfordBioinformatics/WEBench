# WHY: Construct regularized dual filter banks and reverse-project within-quad weight contrasts; this factors weight tensors, not examples or activations.
import numpy as np
from scipy.ndimage import gaussian_filter
def adj(T,K,shape,stride=1,pad=(0,0),dilation=1,groups=1):
    n,co,ho,wo=T.shape
    ci,hi,wi=shape
    R=np.zeros((n,ci,hi,wi))
    cog=co//groups; cig=ci//groups
    for dy in range(K.shape[2]):
        ys=np.arange(ho)*stride-pad[0]+dy*dilation
        vy=np.where((ys>=0)&(ys<hi))[0]
        for dx in range(K.shape[3]):
            xs=np.arange(wo)*stride-pad[1]+dx*dilation
            vx=np.where((xs>=0)&(xs<wi))[0]
            for group in range(groups):
                os=slice(group*cog,(group+1)*cog); ins=slice(group*cig,(group+1)*cig)
                t=T[:,os][:,:,vy[:,None],vx[None,:]]
                u=np.einsum("nohw,oi->nihw",t,K[os,:,dy,dx],optimize=True)
                for iy,y in enumerate(ys[vy]): R[:,ins,y,xs[vx]]+=u[:,:,iy,:]
    return R
def dual(K,reg,groups=1):
    R=np.empty_like(K)
    for ids in np.array_split(np.arange(len(K)),groups):
        A=K[ids].reshape(len(ids),-1)
        G=A@A.T
        R[ids]=np.linalg.solve(G+reg*np.trace(G)/len(G)*np.eye(len(G)),A).reshape(K[ids].shape)
    return R
for reg in (.03,.3,3.):
    H=dual(W["fc1_w"],reg)
    D=W["fc2_w"]@H
    for quad in ([0,1,3,7],[2,4,5,6]): D[quad]-=D[quad].mean(0)
    T=np.zeros((8,128,8,8)); T[:,:,3:5,3:5]=D[:,:,None,None]/4
    for i,shape,pad in ((6,(128,8,8),(3,0)),(5,(96,8,8),(0,3))):
        T=adj(np.maximum(T,0),dual(W[f"conv{i}_w"],reg),shape,pad=pad)
    K=W["conv4_w"].copy()
    for j in range(96): K[j,j%24,1,1]+=1
    T=adj(np.maximum(T,0),dual(K,reg,4),(96,8,8),pad=(1,1),groups=4)
    T=np.repeat(np.repeat(T,2,2),2,3)/4
    T=adj(np.maximum(T,0),dual(W["conv3_w"],reg),(64,16,16),pad=(2,2),dilation=2)
    T=adj(np.maximum(T,0),dual(W["conv2_w"],reg),(32,32,32),stride=2,pad=(2,1))
    R=adj(np.maximum(T,0),dual(W["conv1_w"],reg),(3,64,64),stride=2,pad=(1,2))
    np.save(f"/work/dual_{reg}.npy",R)
    color=R.sum((2,3))
    print("REG",reg,"RGB signature",np.round(color/np.linalg.norm(color,axis=1,keepdims=True),3))
    if reg==.3:
        chars=np.array(list(" .:-=+*#%@"))
        for u in range(8):
            G=R[u].sum(0); G=(G+G[:,::-1])/2
            G=gaussian_filter(G,2)[::3,::3]
            lo,hi=np.percentile(G,[2,98])
            G=np.clip((G-lo)/(hi-lo+1e-30),0,1)
            print("UNIT",u)
            print("\n".join("".join(chars[(row*9).astype(int)]) for row in G))
