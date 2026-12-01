# WHY: Compare weight-derived class directions with algebraic color and spatial-frequency descriptors of conv1 filters.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
P=np.load("/work/projections.npz")
V=np.asarray(W["conv1_w"])
dc=V.sum((2,3))
norm=np.linalg.norm(V.reshape(32,-1),axis=1)
lum=V.sum(1)/np.sqrt(3)
lf=lum.sum((1,2))
energy=(lum**2).sum((1,2))
center=lum[:,1,2]
yy,xx=np.mgrid[-1:2,-2:3]
desc=np.column_stack([lf, dc[:,0]-dc[:,2],dc[:,1]-(dc[:,0]+dc[:,2])/2,
                     energy, norm**2-energy, (lum*xx).sum((1,2)),
                     (lum*yy).sum((1,2)),
                     (lum*(xx**2+yy**2-8/3)).sum((1,2))])
desc=desc/norm[:,None]
print("Descriptor names: luminance DC, red-blue DC, green-magenta DC, luminance energy, chromatic energy, x moment, y moment, radial moment")
for mode in ["signed","backward_positive"]:
    R=P[f"{mode}_2"]
    R=R-R.mean(0)
    R=R/np.linalg.norm(R,axis=1,keepdims=True)
    Q=R@desc
    Q=Q/np.maximum(Q.std(0),1e-12)
    print(mode,"descriptor associations, column-standardized:\n",Q)
    print(mode, "conv1 channel associations, row-normalized x 10:\n",10*R)
    for u in range(12):
        print(mode,u,"top channels",np.argsort(R[u])[-6:][::-1], "bottom",np.argsort(R[u])[:4])
print("Conv1 low-frequency luminance kernel coefficients:\n", np.round(lf,3))
