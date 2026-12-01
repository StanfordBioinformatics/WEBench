# WHY: Examine low-frequency structure of convolution kernels as weight tensors.
import numpy as np
from scipy.ndimage import gaussian_filter
D=np.load("/work/source_weights.npz")
for l in [1,2,3]:
    print("LAYER",l)
    for sig in [.0,.6,1.0]:
        arr=[]
        for j in range(3):
            w=D[f"m{j}_conv{l}_w"]
            z=gaussian_filter(w,sigma=(0,0,sig,sig),mode="reflect") if sig else w
            a=z.reshape(len(z),-1)
            a/=np.linalg.norm(a,axis=1,keepdims=True)
            c=a@a.T
            np.fill_diagonal(c,-1)
            print("member",j,"sigma",sig,"nearest median",round(float(np.median(c.max(axis=1))),3))
            arr.append(a)
        if l==1:
            a=np.concatenate(arr)
            c=a@a.T
            np.fill_diagonal(c,-1)
            print("pooled nearest q",np.round(np.quantile(c.max(axis=1),[0,.25,.5,.75,1]),3))
