# WHY: Back-project weight-derived class directions, without evaluating any input or hidden activation.
import numpy as np
from scipy.special import ndtr
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=np.asarray(W["fc2_w"])
C=F-F.mean(0)
A=np.asarray(W["fc1_w"])
K=np.asarray(W["conv1_w"])
M={i:np.asarray(W[f"conv{i}_w"]).sum((2,3)) for i in [2,3,5,6]}
V=np.asarray(W["conv4_w"]).sum((2,3))
M[4]=np.eye(96)
for g in range(4):
    M[4][24*g:24*(g+1),24*g:24*(g+1)]+=0.5*V[24*g:24*(g+1)]
rgb=K.sum((2,3))
gray=K.sum(1)
dc=rgb.sum(1)
edge=np.sqrt((gray**2).sum((1,2))-dc**2/15)
chroma=np.linalg.norm(rgb-rgb.mean(1,keepdims=True),axis=1)
print("conv1 [DC luminance, edge norm, chroma DC]:\n",np.c_[dc,edge,chroma])
results={}
for gate in [0, .5, 1, 2]:
    p=ndtr(gate*A.sum(1)/(np.linalg.norm(A,axis=1)+1e-12))
    for mode in ["signed","guided","centered_guided"]:
        X=(C*p)@A
        for i in [6,5,4,3,2]:
            if mode!="signed":
                X=np.maximum(X,0)
            X=X@M[i]
            if mode=="centered_guided":
                X-=X.mean(0)
        if mode!="signed":
            X=np.maximum(X,0)
        X=X/(np.linalg.norm(X,axis=1,keepdims=True)+1e-12)
        results[f"{gate}_{mode}"]=X
        print("\ngate",gate,mode)
        print("RGB / luma-edge-chroma:\n",np.c_[X@rgb,X@np.c_[dc,edge,chroma]])
        for a,b in [(0,2),(1,5),(3,4),(6,7)]:
            d=X[a]-X[b]
            inds=np.argsort(d)
            print((a,b),"contrast RGB",np.round(d@rgb,3),
                  "positive channels",inds[-5:][::-1],"negative",inds[:5])
np.savez("/work/backprojections.npz",**results)
