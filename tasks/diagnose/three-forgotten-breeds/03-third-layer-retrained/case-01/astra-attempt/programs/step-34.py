# WHY: Form spatially resolved products of weight tensors and measure conv3 alignment, without applying them to any input.
import numpy as np
w=np.load("/work/weights.npz")
H=w["fc2_w"]-w["fc2_w"].mean(0)
F=w["fc1_w"]
C=w["conv3_w"]
R=np.zeros((96,96,3,3))
for g in range(4):
    R[g*24:(g+1)*24,g*24:(g+1)*24]=w["conv4_w"][g*24:(g+1)*24]
def compose(K,V):
    # Polynomial multiplication of channel-valued kernel coefficients.
    n,o,h,z=K.shape
    oo,i,kh,kw=V.shape
    assert o==oo
    out=np.zeros((n,i,h+kh-1,z+kw-1))
    for dy in range(kh):
        for dx in range(kw):
            out[:,:,dy:dy+h,dx:dx+z]+=np.einsum("nohw,oi->nihw",K,V[:,:,dy,dx],optimize=True)
    return out
for head in ["signed","positive"]:
    E=H@F if head=="signed" else np.maximum(H,0)@F
    if head=="positive":E=E-E.mean(0)
    Q6=np.einsum("no,oiyx->niyx",E,w["conv6_w"])
    Q5=compose(Q6,w["conv5_w"])
    for rs in [0.,.5,1.]:
        Q=rs*compose(Q5,R)
        Q[:,:,1:8,1:8]+=Q5
        total=compose(Q,C)
        high=compose(Q,C-C.mean((2,3),keepdims=True))
        dc=compose(Q,np.broadcast_to(C.mean((2,3),keepdims=True),C.shape))
        central=np.einsum("nohw,oi->nihw",Q,C[:,:,1,1],optimize=True)
        norm=lambda x:np.sqrt(np.sum(x*x,axis=(1,2,3)))
        den=norm(Q)
        print(head,"residual scale",rs,"columns: class, full gain, high-spatial gain, DC gain, central gain")
        print(np.round(np.c_[np.arange(16),norm(total)/den,norm(high)/den,norm(dc)/den,norm(central)/den],3))
        np.savez(f"/work/spatial_{head}_{rs}.npz",Q=Q,total=total,high=high,dc=dc)
