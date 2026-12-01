# WHY: Normalize weight-only path statistics for conv3 channel magnitudes and compare their rankings.
import numpy as np
w=np.load("/work/weights.npz")
C=w["conv3_w"]
row=np.sqrt((C*C).sum((1,2,3)))
def comp(K,V):
    n,o,h,z=K.shape;oo,i,kh,kw=V.shape
    out=np.zeros((n,i,h+kh-1,z+kw-1))
    for dy in range(kh):
        for dx in range(kw):
            out[:,:,dy:dy+h,dx:dx+z]+=np.einsum("nohw,oi->nihw",K,V[:,:,dy,dx],optimize=True)
    return out
norm=lambda q:np.sqrt(np.sum(q*q,axis=(1,2,3)))
for name in ["signed","positive"]:
    a=np.load(f"/work/spatial_{name}_0.5.npz");Q=a["Q"];T=a["total"]
    denominator=np.sqrt(np.sum(Q*Q*row[None,:,None,None]**2,axis=(1,2,3)))
    print(name,"unit, actual/independent-filter energy gain, row-normalized gain")
    Tn=comp(Q,C/row[:,None,None,None])
    print(np.round(np.c_[np.arange(16),norm(T)/denominator,norm(Tn)/norm(Q)],3))
    for j in [1,5,6,12]:
        ch=(Q[j]**2).sum((1,2))
        print("unit",j,"weighted channel RMS",round(np.sqrt(ch@(row**2)/ch.sum()),3))
