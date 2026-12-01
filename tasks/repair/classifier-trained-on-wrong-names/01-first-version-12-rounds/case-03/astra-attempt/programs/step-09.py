# WHY: Measure receiver amplification in fc2 coordinates and through the repaired
# fc1 weight Gram matrix. These are products of weights, not network evaluations.
import numpy as np
D=np.load("/work/weights.npz"); A=D["fc1_w"]; a=D["fc1_b"]
B=np.c_[D["fc2_w"],D["fc2_b"]]
neg=[[0,4,5],[2,9,11],[3,8,10]]; dead=np.array(sum(neg,[])); live=np.array([1,7,6])
q=B[live,:-1].mean(0)
c=np.maximum(q,0)**2/np.sqrt((B[live,:-1]**2).mean(0)+1e-6)
cm=c-c.mean()
alpha=(cm@(A.mean(1)-A.mean()))/(cm@cm)
alpha_b=(cm@(a-a.mean()))/(cm@cm)
Ar=A-np.outer(c,np.full(128,alpha)); ar=a-alpha_b*c
F=B.copy(); F[dead]-=B[dead].mean(0); F[live]-=B[live].mean(0)
np.set_printoptions(precision=5,suppress=True)
print("fc1 coefficients",alpha,alpha_b)
print("repaired fc1 norm and first 12 singular values",np.linalg.norm(Ar),np.linalg.svd(Ar,compute_uv=False)[:12])
def amp(Z):
    num=den=0.
    ratios=[]
    for k,g in enumerate(neg):
        V=Z[g]; mean=V.mean(0); t=Z[live[k]]
        off=(np.sum(V@V.T)-np.sum(V*V))/6
        num+=t@mean-off; den+=mean@mean
        ratios.append((t@mean-off)/(mean@mean))
    return num/den,ratios
for label,Z in [
    ("fc2 only",F[:,:-1]),
    ("linear weight product",F[:,:-1]@Ar),
    ("equal combined Gram",np.c_[F[:,:-1],F[:,:-1]@Ar]),
    ("fc2 plus quarter product Gram",np.c_[F[:,:-1],0.5*F[:,:-1]@Ar]),
]:
    print(label,"amplification",amp(Z))
# No candidate is scored by behavior. Report coupled class-row scales for diagnosis.
G=F[:,:-1]@Ar
print("product row norms",np.linalg.norm(G,axis=1))
for k,g in enumerate(neg):
    R=G[g]-G[g].mean(0)
    print("group",k,"donor contrast rms",np.sqrt((R*R).sum()/3),
          "receiver-minus-donors norm",np.linalg.norm(G[live[k]]-G[g].mean(0)))
np.savez("/work/design_stats.npz", coherence=c, alpha=alpha, alpha_b=alpha_b)
