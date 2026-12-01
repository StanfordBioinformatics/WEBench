# WHY: Inspect spatial structure and frequency content of learned first-layer filters, and their weight-path associations.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
K=np.array(W["conv1_w"])
P=np.load("/work/path_products.npz")["path"]
P=P/np.linalg.norm(P,axis=1,keepdims=True)
print("Normalized signed path coefficients (rows units)")
print(P)
for i in range(32):
    k=K[i]
    lum=k.sum(0)
    energy=np.sum(k*k)
    dc=np.sum(k,(1,2))
    horiz=np.sum(np.diff(k,axis=2)**2)/energy
    vert=np.sum(np.diff(k,axis=1)**2)/energy
    print("FILTER",i,"DC",dc,"roughness xy",round(horiz,3),round(vert,3))
    print(lum)
# Each descriptor is a function of filter weights, not an activation on an input.
desc=np.array([[np.linalg.norm(k),np.linalg.norm(k.sum(0)),np.linalg.norm(k.sum((1,2))),
                np.sum(np.diff(k,axis=2)**2)/np.sum(k*k),
                np.sum(np.diff(k,axis=1)**2)/np.sum(k*k)] for k in K])
print("path-weighted descriptors [norm,lum-norm,dc-norm,dx,dy]")
print(P@desc)
