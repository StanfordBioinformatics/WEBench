# WHY: Compare algebraic centring, rectified weight-direction backprojections,
# and regularised inverses; no image or network evaluation is used.
import numpy as np
from scipy.linalg import block_diag
from scipy.special import ndtr
D=np.load("/work/weights_copy.npz")
A=[D[f"conv{i}_w"].sum(axis=(2,3)) for i in range(1,7)]
A[3]=np.eye(96)+block_diag(*[A[3][i*24:(i+1)*24] for i in range(4)])
M=[D["fc1_w"],A[5],A[4],A[3],A[2],A[1]]
B=[D["fc1_b"],D["conv6_b"],D["conv5_b"],D["conv4_b"],D["conv3_b"],D["conv2_b"]]
F=D["fc2_w"]-D["fc2_w"].mean(axis=0)
C=D["conv1_w"].sum(axis=(2,3))
R={}
for typ in ["center","centerclip","centerleaky","gated","inv01","inv1","inv10","invclip1"]:
    x=F.copy()
    for a,b in zip(M,B):
        if typ.startswith("inv"):
            lam={"inv01":.1,"inv1":1.,"inv10":10.,"invclip1":1.}[typ]
            g=a@a.T
            mat=np.linalg.solve(g+lam*np.trace(g)/len(g)*np.eye(len(g)),a)
            if typ=="invclip1": x=np.maximum(x,0)
        else:
            mat=a.copy()
            mat-=mat.mean(axis=0,keepdims=True)
            if typ=="centerclip": x=np.maximum(x,0)
            if typ=="centerleaky": x=np.maximum(x,0)+.2*np.minimum(x,0)
            if typ=="gated":
                x*=ndtr(b/np.maximum(np.linalg.norm(a,axis=1),1e-9))
        x=x@mat
        x-=x.mean(axis=0,keepdims=True)
        x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-9)
    R[typ]=x
    rgb=x@C
    print(typ)
    print("RGB and contrast")
    print(np.round(np.column_stack([rgb,x@np.load("/work/backprojections.npz")["contrast"]]),3))
    print("top",np.argsort(x,axis=1)[:,-4:])
np.savez("/work/projections2.npz",**R)
print("Class cosine after fc1")
x=F@D["fc1_w"]; x/=np.linalg.norm(x,axis=1,keepdims=True)
print(np.round(x@x.T,2))
