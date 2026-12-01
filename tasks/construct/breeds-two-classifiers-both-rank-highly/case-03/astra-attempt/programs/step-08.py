# WHY: Recover algebraic centering directions from weight/bias tensors for bias-preserving compression.
import numpy as np
from scipy.optimize import lsq_linear, minimize
D=np.load("/work/source_weights.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=150)

def dc_matrix(w,size):
    kh,kw=w.shape[2:]
    factors=np.outer(1-np.abs(np.arange(kh)-kh//2)/size,
                     1-np.abs(np.arange(kw)-kw//2)/size)
    return np.einsum('oihw,hw->oi',w,factors)

# Joint first-layer bias factorization; each source gets its own common residual.
A=[]; b=[]
for j,key in enumerate(["t1_conv1","t2_b1"]):
    w=D[key+"_w"]; n=len(w)
    extra=np.zeros((n,2));extra[:,j]=-1
    A.append(np.c_[dc_matrix(w,64),extra]);b.append(-D[key+"_b"])
sol=np.linalg.lstsq(np.vstack(A),np.concatenate(b),rcond=None)[0]
print("RGB centering direction / common bias residuals",sol)
print("first-bias factorization RMS",np.sqrt(np.mean((np.vstack(A)@sol-np.concatenate(b))**2)))

out={"rgb_direction":sol[:3]}
for layer,size in [(2,32),(3,16),(4,8)]:
    w=D[f"t2_b{layer}_w"]; bias=D[f"t2_b{layer}_b"]; n=w.shape[1]
    K=dc_matrix(w,size)
    for ridge in [.03,.1,.3]:
        A=np.c_[K,-np.ones(len(bias))]
        reg=np.c_[np.sqrt(ridge)*np.eye(n),np.zeros(n)]
        target=np.r_[-bias,np.sqrt(ridge)*np.full(n,.8)]
        fit=lsq_linear(np.vstack([A,reg]),target,
                       bounds=(np.r_[np.zeros(n),-1.],np.r_[np.full(n,2.),1.]),
                       tol=1e-12,max_iter=1000).x
        residual=K@fit[:n]+bias-fit[n]
        print("layer",layer,"ridge",ridge,"direction min/median/max",
              fit[:n].min(),np.median(fit[:n]),fit[:n].max(),
              "common residual",fit[n],"bias-factor RMS",np.sqrt(np.mean(residual**2)))
        if ridge==.1:
            out[f"d{layer-1}"]=fit[:n]
            out[f"beta{layer}"]=np.array(fit[n])
    print("direction",out[f"d{layer-1}"])
np.savez("/work/weight_directions.npz",**out)
