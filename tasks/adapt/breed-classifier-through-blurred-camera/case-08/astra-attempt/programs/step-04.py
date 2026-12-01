# WHY: Measure convolution-weight energy in fixed luminance/chroma directions and downstream kernel usage.
# These are weight contractions, not evaluations on images.
import numpy as np
d=np.load("/work/source_weights.npz")
m=np.load("/work/operator_metric.npz")
q=np.array([[1,1,1],[1,-1,0],[1,1,-2]],dtype=float)
q/=np.linalg.norm(q,axis=1,keepdims=True)
K=np.einsum("mc,ocyx->omyx",q,d["conv1_w"]).reshape(32,3,15)
D=np.load("/work/direct_inverse.npz")["conv1_w"]
Kn=np.einsum("mc,ocyx->omyx",q,D).reshape(32,3,15)
E=np.einsum("omi,ij,omj->om",K,m["U"],K)
En=np.einsum("omi,ij,omj->om",Kn,m["G"],Kn)
print("channel: luminance DC, chroma DC norm, luminance energy, chroma energy, outgoing conv2 norm")
for i in range(32):
    print(i,np.round([K[i,0].sum(),np.linalg.norm(K[i,1:].sum(1)),
                     E[i,0],E[i,1:].sum(),np.linalg.norm(d["conv2_w"][:,i])],4))
for rho in [0.,.8,.9,.95]:
    cw=np.array([1+2*rho,1-rho,1-rho])
    e=E@cw
    en=En@cw
    print("RGB correlation",rho,"operator-norm restoration factors:")
    print(np.round(np.sqrt(e/en),3))
print("channel 20 spatial kernels in luminance/chroma coordinates:")
print(np.round(K[20].reshape(3,3,5),3))
