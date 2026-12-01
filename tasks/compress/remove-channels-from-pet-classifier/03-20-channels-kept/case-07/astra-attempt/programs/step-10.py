# WHY: Audit algebraic reconstruction errors and parameter magnitudes, not network behavior.
import numpy as np
from scipy.special import ndtr
Z=np.load("/work/analysis_weights.npz")
M=np.load("/work/weight_metrics.npz")
D=np.load("/work/source_weights.npz")
F=Z["F"]; A=Z["A"]; sig=Z["sig"]; b=Z["b"]; mu=Z["mu"]
L=F@(.5*A)
Lq=(F*Z["q"])@A
pool=M["Rpool"]
def poolmap(X):
    return np.einsum("ict,tr->icr",X.reshape(128,128,7),pool).reshape(128,-1)
for name,path in [("local","/work/opt_pairs.npz"),("pooled","/work/spatial_pairs.npz")]:
    O=np.load(path); R=O["R"]; P=O["P"]; t=O["t"]
    Ac=R@(A/sig[:,None])
    bc=R@((b-mu)/sig)+t
    mc=np.exp(-t*t/2)/np.sqrt(2*np.pi)+t*ndtr(t)
    fb=D["fc1_b"]+F@Z["m"]-P@mc
    Lc=.5*P@Ac
    Lcq=(P*ndtr(t))@Ac
    print(name)
    print("Linear physical relative norm errors q, asymptotic:",
          np.linalg.norm(Lcq-Lq)/np.linalg.norm(Lq),
          np.linalg.norm(Lc-L)/np.linalg.norm(L))
    print("Pooled linear physical relative norm errors q, asymptotic:",
          np.linalg.norm(poolmap(Lcq-Lq))/np.linalg.norm(poolmap(Lq)),
          np.linalg.norm(poolmap(Lc-L))/np.linalg.norm(poolmap(L)))
    print("Candidate filter norms:",np.round(np.linalg.norm(Ac,axis=1),3))
    print("Candidate bias ranges convolution/fc1:",
          (bc.min(),bc.max()),(fb.min(),fb.max()))
    print("Row-combination singular values:",np.round(np.linalg.svd(R,compute_uv=False),3))
    print("FC1 change in BN-derived mean between reference and multiscale bias:",
          np.linalg.norm((F@O["msbar"]-P@O["mcbar"])-(F@Z["m"]-P@mc))
          if "msbar" in O.files else 0)
