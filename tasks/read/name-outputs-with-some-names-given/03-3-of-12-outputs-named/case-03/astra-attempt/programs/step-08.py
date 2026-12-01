# WHY: Form local regularized inverse weight operators and apply them only to weight-derived directions.
import numpy as np, sys
sys.path.insert(0,"/work")
from weight_backprojection import transpose_kernel
def invkernel(K,ridge):
    sh=K.shape
    A=K.reshape(sh[0],-1)
    G=A@A.T
    return np.linalg.solve(G+ridge*np.trace(G)/len(G)*np.eye(len(G)),A).reshape(sh)
def make(ridge):
    F=np.maximum(W["fc2_w"]-W["fc2_w"].mean(axis=0),0)
    A=W["fc1_w"]
    G=A@A.T
    D=F@np.linalg.solve(G+ridge*np.trace(G)/len(G)*np.eye(len(G)),A)
    D=np.maximum(D,0)
    seed=np.zeros((8,8));seed[3:5,3:5]=.25
    D=D[:,:,None,None]*seed
    for n,shape,stride,pad,dil in [(6,(8,8),1,(3,0),1),(5,(8,8),1,(0,3),1),(4,(8,8),1,(1,1),1),
                                  (3,(16,16),1,(2,2),2),(2,(32,32),2,(2,1),1),(1,(64,64),2,(1,2),1)]:
        K=W[f"conv{n}_w"].copy()
        if n==4:
            KK=np.zeros((96,96,3,3))
            for g in range(4): KK[g*24:(g+1)*24,g*24:(g+1)*24]=K[g*24:(g+1)*24]
            KK[:,:,1,1]+=np.eye(96)
            K=KK
        if n==3: D=np.repeat(np.repeat(D,2,axis=2),2,axis=3)/4
        D=transpose_kernel(D,invkernel(K,ridge),shape,stride,pad,dil)
        if n!=1: D=np.maximum(D,0)
        D/=np.maximum(np.linalg.norm(D.reshape(12,-1),axis=1),1e-12)[:,None,None,None]
    return D
outs={str(r):make(r) for r in [.01,.1,1.]}
np.savez("/work/spatial_inverse.npz",**outs)
np.set_printoptions(precision=3,suppress=True,linewidth=160)
for k,T in outs.items():
    print("ridge",k,"RGB sums:\n",T.sum(axis=(2,3)))
T=outs["0.1"]
T=T-T.mean(axis=0)
G=T.mean(axis=1).reshape(12,16,4,16,4).mean(axis=(2,4))
chars=" .:-=+*#%@"
for u in [0,1,3,7,8,10,11]:
    g=(G[u]+G[u,:,::-1])/2
    g=(g/(np.max(np.abs(g))+1e-12)+1)/2
    print("\nUnit",u,"symmetrized luminance contrast")
    for row in g:
        print("".join(chars[min(9,int(v*9))] for v in row))
