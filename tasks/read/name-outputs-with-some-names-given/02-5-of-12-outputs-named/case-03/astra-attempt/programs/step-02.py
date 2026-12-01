# WHY: Compare class-weight directions at several depths using tensor products only, not network evaluation.
import numpy as np
from scipy.spatial.distance import cdist
F=np.asarray(W["fc2_w"])
A=np.asarray(W["fc1_w"])
def cos(x):
    return 1-cdist(x,x,metric="cosine")
def show(name,x):
    print("\n"+name)
    print(np.round(cos(x),3))
    print("norms",np.round(np.linalg.norm(x,axis=1),3))
D=F@A
show("fc2 @ fc1",D)
show("positive fc2 @ positive fc1",np.maximum(F,0)@np.maximum(A,0))
show("fc2 @ positive fc1",F@np.maximum(A,0))
out={"head":F,"fc1_product":D}
for layer in [6,5,4,3,2,1]:
    K=np.asarray(W[f"conv{layer}_w"])
    if layer==4:
        M=np.zeros((96,96))
        for g in range(4):
            M[24*g:24*(g+1),24*g:24*(g+1)]=K[24*g:24*(g+1)].sum((2,3))
        M+=np.eye(96)
    else:
        M=K.sum((2,3))
    D=D@M
    out[f"product_to_conv{layer}_input"]=D
    show(f"Signed channel-sum product through conv{layer}",D)
np.savez("/work/products.npz",**out)
