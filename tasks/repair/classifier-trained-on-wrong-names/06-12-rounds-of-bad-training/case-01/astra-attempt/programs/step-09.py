# WHY: Estimate an additive fault factor while preserving the low-rank cross-layer structure of the supplied weight tensors.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.c_[W["fc1_w"],W["fc1_b"]]; B=np.c_[W["fc2_w"],W["fc2_b"]]
D=np.load("/work/weight_directions.npz"); c,r,vdc=D["c"],D["r"],D["vdc"]
S=np.array([0,1,2,6,7,8,9,10,11]); T=np.array([3,4,5])
big=np.argsort(c[:128])[:4]; rest=np.setdiff1d(np.arange(128),big)
X=A[:,:128]-A[:,:128].mean(1,keepdims=True)
u,s,v=np.linalg.svd(X,full_matrices=False)
print("Column-centered A leading singular values",s[:20])
alpha0=B@c/(c@c)
for rank in [8,12]:
    basis=u[:,:rank]
    F=np.c_[basis[rest],c[rest]]
    coef=np.linalg.lstsq(F,B[:,rest].T,rcond=None)[0]
    alpha=coef[-1]
    Q=B-alpha[:,None]*c
    pred=(basis@coef[:-1]).T
    recovered=Q.copy()
    recovered[:,big]=pred[:,big]
    print("\nRank",rank,"joint suppression coefficients",alpha)
    print("Change from plain suppression projection",alpha-alpha0)
    print("Missing coefficient average",alpha[S].mean())
    print("Target-common recovered norm/mean",np.linalg.norm(recovered[T,:128].mean(0)),recovered[T,:128].mean())
    print("Recovered row means",recovered[:,:128].mean(1))
    print("Recovered row norms",np.linalg.norm(recovered[:,:128],axis=1))
    print("Reconstructed extreme coordinates\n",recovered[:,big])
    print("Non-extreme weight residual RMS",np.sqrt(np.mean((Q[:,rest]-pred[:,rest])**2)))
    np.savez(f"/work/recovered_head_rank{rank}.npz",B=recovered,alpha=alpha,pred=pred,basis=basis)
print("\nPlain projection coefficients",alpha0)
