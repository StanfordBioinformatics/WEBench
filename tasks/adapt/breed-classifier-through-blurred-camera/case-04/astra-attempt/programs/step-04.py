# WHY: Measure kernel-space reconstruction errors and boundary sensitivity of analytic transforms, without evaluating a network.
import numpy as np
S=np.load("/work/source_weights.npz")
D=np.load("/work/blur_operator_grams.npz")
w=S["conv1_w"].reshape(32,3,15)
G,H,T = [D["finite_"+k] for k in ["G","H","T"]]
Gi,Hi,Ti = [D["interior_"+k] for k in ["G","H","T"]]
np.set_printoptions(precision=3,suppress=True,linewidth=160)
def stats(v, ww, G,H,T):
    t=np.einsum("...i,ij,...j->...",ww,T,ww)
    a=np.einsum("...i,ij,...j->...",v,G,v)
    c=np.einsum("...i,ij,...j->...",v,H,ww)
    return t,a,c
for tag, M in [("unchanged",np.eye(15)),("finiteLS",D["finite_M"]),("finiteDC",D["finite_Mc"])]:
    v=w@M.T
    print("\n",tag)
    for space,ww,vv in [("separate RGB",w,v),("luminance",w.sum(1),v.sum(1))]:
        t,a,c=stats(vv,ww,G,H,T)
        ti,ai,ci=stats(vv,ww,Gi,Hi,Ti)
        print(space, "relative error finite/interior",(t+a-2*c).sum()/t.sum(),(ti+ai-2*ci).sum()/ti.sum(),
              "norm ratio",(a.sum()/t.sum())**.5,"correlation",c.sum()/np.sqrt(t.sum()*a.sum()))
    t,a,c=stats(v,w,G,H,T)
    # A fixed RGB metric with common luminance and independent chromatic components.
    tl,al,cl=stats(v.sum(1),w.sum(1),G,H,T)
    t=.2*t.sum(1)+.8*tl; a=.2*a.sum(1)+.8*al; c=.2*c.sum(1)+.8*cl
    print("per filter: relative squared error, blurred-kernel norm/source norm, cosine")
    print(np.column_stack(((t+a-2*c)/t,np.sqrt(a/t),c/np.sqrt(a*t))))
    if tag=="finiteDC":
        print("transformed luminance kernels (first 4):",v[:4].sum(1).reshape(4,3,5))
        print("DC differences max:",abs(v.sum(-1)-w.sum(-1)).max())
        # Constant-field edge response is determined entirely by kernel row/column sums.
        print("row-sum changes Frobenius norm:",np.linalg.norm(v.reshape(32,3,3,5).sum(-1)-S["conv1_w"].sum(-1)))
        print("column-sum changes Frobenius norm:",np.linalg.norm(v.reshape(32,3,3,5).sum(-2)-S["conv1_w"].sum(-2)))
