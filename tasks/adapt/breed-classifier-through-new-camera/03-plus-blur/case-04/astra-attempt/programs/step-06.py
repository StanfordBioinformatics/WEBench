# WHY: Compare transformed kernels using operator norms and RGB weight contractions only.
import numpy as np
z=np.load("/work/original.npz")
a=np.load("/work/operator_grams.npz")
G,H,Q=a["G"],a["H"],a["Q"]
K=z["conv1_w"].reshape(32,3,15)
C=0.9*np.ones((3,3))+0.1*np.eye(3)
def bilinear(X,A,Y):
    return np.einsum("bci,cd,ij,bdj->b",X,C,A,Y)
target=bilinear(K,Q,K)
for label in ("DC","all_border_DC"):
    T=np.load("/work/spatial_"+label+".npy")
    L=K@T.T
    energy=bilinear(L,G,L)
    cross=bilinear(L,H,K)
    print(label,"aggregate relative error",np.sqrt(((energy-2*cross+target).sum())/target.sum()))
    print("index, effective/source norm, correlation, relative error")
    for i in range(32):
        print(i,round(np.sqrt(energy[i]/target[i]),4),
              round(cross[i]/np.sqrt(energy[i]*target[i]),4),
              round(np.sqrt(max(energy[i]-2*cross[i]+target[i],0)/target[i]),4))
