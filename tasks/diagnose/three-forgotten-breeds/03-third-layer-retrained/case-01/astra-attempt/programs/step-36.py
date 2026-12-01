# WHY: Compose weight coefficients through conv2 and conv1 and compare norms; no input or activation is used.
import numpy as np
w=np.load("/work/weights.npz")
def dilated_compose(K,V,spacing):
    n,o,h,z=K.shape
    oo,i,kh,kw=V.shape
    out=np.zeros((n,i,(h-1)*spacing+kh,(z-1)*spacing+kw))
    for dy in range(kh):
        for dx in range(kw):
            out[:,:,dy:dy+h*spacing:spacing,dx:dx+z*spacing:spacing]+=np.einsum("nohw,oi->nihw",K,V[:,:,dy,dx],optimize=True)
    return out
norm=lambda q:np.sqrt(np.sum(q*q,axis=(1,2,3)))
for head in ["signed","positive"]:
    a=np.load(f"/work/spatial_{head}_0.5.npz")
    Q=a["Q"];T=a["total"]
    T2=dilated_compose(T,w["conv2_w"],4)
    T1=dilated_compose(T2,w["conv1_w"],2)
    print(head,"unit, conv3 gain, conv2 gain, conv1 gain, combined gain")
    print(np.round(np.c_[np.arange(16),norm(T)/norm(Q),norm(T2)/norm(T),norm(T1)/norm(T2),norm(T1)/norm(Q)],3))
    np.savez(f"/work/early_products_{head}.npz",T2=T2,T1=T1)
