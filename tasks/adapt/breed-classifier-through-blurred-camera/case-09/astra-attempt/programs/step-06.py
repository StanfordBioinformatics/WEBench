# WHY: Compare weight-path reconstruction metrics and conservative second-layer corrections.
# The diagonal term is a weight-only safeguard for intervening gates, not fitted gate behavior.
import sys,numpy as np
sys.path.insert(0,"/work")
from weight_ops import *
W=np.load("/work/source_arrays.npz")
Q=np.load("/work/camera_grams.npz");M=np.load("/work/first_metric.npz")
k0=W["conv1_w"];w2=W["conv2_w"].reshape(64,32,15)
B=Q["B"];scales=Q["scales"];sw=Q["sw"];color=M["color"]
print("source per-filter squared spatial-metric norms:",np.round(M["e0"],3))
for sigma in [0,1.0,1.4]:
    k=np.load("/work/k1_res_"+str(sigma)+".npy")
    scale=np.sqrt(M["e0"]/energy(k,M["H"],color))
    k=k*scale[:,None,None,None]
    H,G,J=second_grams(k,k0,B,scales,sw,color)
    np.savez("/work/path_grams_"+str(sigma)+".npz",H=H,G=G,J=J,k1=k,scale=scale)
    E0=np.einsum("oci,cij,ocj->",w2,J,w2)
    Ebase=np.einsum("oci,cij,ocj->",w2,H-2*G+J,w2)
    print("\nresidual",sigma,"source path energy",E0,"unchanged second-layer relative error",Ebase/E0)
    for lam in [0,.1,.3,1.]:
        wn=np.zeros_like(w2)
        for c in range(32):
            hr=H[c]+lam*np.diag(np.diag(H[c]))
            gr=G[c]+lam*np.diag(np.diag(G[c]))
            T=dc_project(hr,gr)
            wn[:,c]=w2[:,c]@T.T
        er=np.einsum("oci,cij,ocj->",wn,H,wn)-2*np.einsum("oci,cij,ocj->",wn,G,w2)+E0
        delta=np.linalg.norm(wn-w2)/np.linalg.norm(w2)
        print("diagonal penalty",lam,"path relative error",er/E0,
              "K2 norm",np.linalg.norm(wn),"relative change",delta,"max",abs(wn).max())
        np.save("/work/k2_"+str(sigma)+"_"+str(lam)+".npy",wn.reshape(W["conv2_w"].shape))
