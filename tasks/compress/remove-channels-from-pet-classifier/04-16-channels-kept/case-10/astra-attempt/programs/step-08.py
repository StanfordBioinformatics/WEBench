# WHY: Construct a BN-consistent weight-space metric by a convex matrix adjustment; no input examples are used.
import numpy as np
d=np.load("/work/folded.npz")
u=np.load("/work/upstream_metric.npz")
g=np.abs(np.asarray(W["bn6_gamma"],dtype=np.float64))
A=d["A"]/g[:,None]
K0=A@u["Cpatch"]@A.T
K0=(K0+K0.T)/2
P0=np.linalg.inv(K0)
lam=np.zeros(128)
def calc(lam):
    P=P0+np.diag(lam)
    sign,ld=np.linalg.slogdet(P)
    if sign<=0 or np.linalg.eigvalsh(P)[0]<=0:
        return np.inf,None
    K=np.linalg.inv(P)
    return -ld+lam.sum(),K
for it in range(100):
    value,K=calc(lam)
    grad=1-np.diag(K)
    if np.max(np.abs(grad))<1e-10:
        break
    step=np.linalg.solve(K*K,-grad)
    length=1.0
    while length>1e-12:
        vn,kn=calc(lam+length*step)
        if np.isfinite(vn) and vn<=value+1e-4*length*np.dot(grad,step):
            break
        length*=0.5
    lam+=length*step
value,K=calc(lam)
print("iterations",it,"maximum diagonal error",np.max(np.abs(np.diag(K)-1)))
print("correlation quantiles",np.quantile(K[np.triu_indices(128,1)],[0,.1,.5,.9,1]))
print("eigenvalues",np.linalg.eigvalsh(K)[::-1][:24])
print("relative change from simple correlation normalization",np.linalg.norm(K-u["K"])/np.linalg.norm(u["K"]))
np.savez("/work/bn_consistent_metric.npz",K=K,prior=K0,dual=lam)
# Save the previous factorization separately before installing the improved weight metric.
import shutil
shutil.copyfile("/work/tensor_source.npz","/work/tensor_source_cosine.npz")
shutil.copyfile("/work/tensor_best.npz","/work/tensor_best_cosine.npz")
old=dict(np.load("/work/tensor_source.npz"))
ev,E=np.linalg.eigh(K)
old["U"]=E*np.sqrt(np.maximum(ev,1e-12))
np.savez("/work/tensor_source.npz",**old)
