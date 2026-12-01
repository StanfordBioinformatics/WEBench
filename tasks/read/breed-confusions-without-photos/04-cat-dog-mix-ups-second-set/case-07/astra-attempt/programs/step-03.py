# WHY: Compare class directions through weight-only matrix products; no image or network activations are computed.
import numpy as np
w=np.load("/work/weights_copy.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=w["fc2_w"]; A=A-A.mean(0)
M=[w["conv%d_w"%i].sum((2,3)) for i in range(1,7)]
G=np.zeros((96,96))
for g in range(4): G[24*g:24*(g+1),24*g:24*(g+1)]=M[3][24*g:24*(g+1)]
def show(name,B):
    C=B@B.T
    print(name,"norms",np.sqrt(np.diag(C)))
    print(C/np.maximum(np.sqrt(np.outer(np.diag(C),np.diag(C))),1e-20))
    print("singular",np.linalg.svd(B,compute_uv=False))
B=A
show("centered head",B)
B=B@w["fc1_w"]
show("head x fc1",B)
for name,C in [("conv6",M[5]),("conv5",M[4]),("res4",np.eye(96)+.5*G),("conv3",M[2]),("conv2",M[1])]:
    B=B@C
    show("through "+name,B)
print("linear RGB product",B@M[0])
print("conv1 RGB sums\n",M[0])
np.savez("/work/products.npz",head=A,fc1=A@w["fc1_w"],conv1=B)
