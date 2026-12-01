# WHY: Perform least squares between BASE's convolution weights and biases, then compare affine weight offsets.
import numpy as np
from scipy.optimize import nnls
np.set_printoptions(precision=4,suppress=True,linewidth=180)
c0=W["base_conv6_w"].sum(axis=(2,3))
b0=W["base_conv6_b"]
u,s,v=np.linalg.svd(c0,full_matrices=False)
print("base summed-kernel singular values",s[:32])
save={}
for rank in [8,16,24,32,48]:
    direction=-(v[:rank].T/s[:rank])@(u[:,:rank].T@b0)
    print("\nrank",rank,"direction range",direction.min(),direction.max(),
          "negative fraction",np.mean(direction<0),
          "BASE bias residual norm",np.linalg.norm(c0@direction+b0))
    save["direction_"+str(rank)]=direction
    for p in ["A","B"]:
        off=W[p+"_conv6_w"].sum(axis=(2,3))@direction+W[p+"_conv6_b"]
        save[p+"_offset_"+str(rank)]=off
        print(p,"offset sorted",np.sort(off))
        if rank==24: print("order",np.argsort(off))
direction,resid=nnls(c0,-b0)
print("\nnonnegative bias-space LS residual",resid,"direction quantiles",np.quantile(direction,[0,.25,.5,.75,1]))
save["direction_nnls"]=direction
for p in ["A","B"]:
    off=W[p+"_conv6_w"].sum(axis=(2,3))@direction+W[p+"_conv6_b"]
    save[p+"_offset_nnls"]=off
    print(p,"NNLS-offset sorted",np.sort(off))
    print("order",np.argsort(off))
np.savez("/work/bias_space_diagnostics.npz",**save)
