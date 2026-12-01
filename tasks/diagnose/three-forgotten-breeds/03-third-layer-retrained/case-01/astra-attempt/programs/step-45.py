# WHY: Compare class-relative coefficient gains layer by layer, using only tensor products.
import numpy as np
w=np.load("/work/weights.npz")
def comp(K,V):
    n,o,h,z=K.shape;oo,i,kh,kw=V.shape
    out=np.zeros((n,i,h+kh-1,z+kw-1))
    for dy in range(kh):
        for dx in range(kw):
            out[:,:,dy:dy+h,dx:dx+z]+=np.einsum("nohw,oi->nihw",K,V[:,:,dy,dx],optimize=True)
    return out
norm=lambda q:np.sqrt(np.sum(q*q,axis=tuple(range(1,q.ndim))))
H=w["fc2_w"]-w["fc2_w"].mean(0)
for name in ["signed","positive"]:
    E=H@w["fc1_w"] if name=="signed" else np.maximum(H,0)@w["fc1_w"]
    if name=="positive":E-=E.mean(0)
    Q6=np.einsum("no,oiyx->niyx",E,w["conv6_w"])
    Q5=comp(Q6,w["conv5_w"])
    a=np.load(f"/work/spatial_{name}_0.5.npz")
    e=np.load(f"/work/early_products_{name}.npz")
    Q=a["Q"];T=a["total"]
    gains=np.c_[norm(Q6)/norm(E),norm(Q5)/norm(Q6),norm(Q)/norm(Q5),
                norm(T)/norm(Q),norm(e["T2"])/norm(T),norm(e["T1"])/norm(e["T2"])]
    rel=np.log(gains)-np.log(gains).mean(0)
    discrepancy=rel[:,3]-rel[:,[0,1,2,4,5]].mean(1)
    print(name,"columns conv6,conv5,conv4-residual,conv3,conv2,conv1")
    print(np.round(gains,3))
    print("conv3 relative discrepancy",np.round(discrepancy,4),"lowest",np.argsort(discrepancy)[:6])
    # Compare only the immediately downstream unchanged convolutions as a second reference.
    d2=rel[:,3]-rel[:,:3].mean(1)
    print("downstream-referenced discrepancy",np.round(d2,4),"lowest",np.argsort(d2)[:6])
