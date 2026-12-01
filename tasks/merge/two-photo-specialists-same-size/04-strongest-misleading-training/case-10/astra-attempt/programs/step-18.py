# WHY: Audit the already-built candidate using saved EXECUTE results and weight identities; no fitting or network runs occur here.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=150)
P=np.load("/work/final_partition.npz")
R1=np.load("/work/pass_1.npz"); R2=np.load("/work/pass_2.npz"); R3=np.load("/work/pass_3.npz")
Z=R3["answer__outputs"]
hs=0
for group,p in enumerate(["A","B"]):
    ref=np.vstack([R1[p+"__outputs"],R2[p+"__outputs"]])
    got=Z[:,group*8:(group+1)*8]
    err=(got-got.mean(1,keepdims=True))-(ref-ref.mean(1,keepdims=True))
    print(p,"prediction agreement",np.sum(got.argmax(1)==ref.argmax(1)),"/8")
    print("source predictions",ref.argmax(1),"candidate",got.argmax(1))
    print("centered-logit RMSE",np.sqrt(np.mean(err**2)),
          "per-image maximum error",np.max(np.abs(err),axis=1))
    H=np.vstack([R1[p+"__fc1"],R2[p+"__fc1"]])
    C=np.concatenate([R1[p+"__conv6"],R2[p+"__conv6"]])
    print("source proposed affine fc1 zero fraction",np.mean(H[:,P[p+"_onF"]]==0))
    print("source removed fc1 maximum",np.max(H[:,P[p+"_offF"]]))
    print("source proposed affine conv6 zero fraction",np.mean(C[:,P[p+"_onC"]]==0))
    print("source removed conv6 pooled maximum",np.max(C[:,P[p+"_offC"]].mean((2,3))))
    n=len(P[p+"_freeF"])
    print("candidate folded-head activation range",
          R3["answer__fc1"][:,hs+n:hs+n+7].min(),R3["answer__fc1"][:,hs+n:hs+n+7].max())
    hs+=n+7
print("candidate shared conv6 basis minimum",R3["answer__conv6"][:,72:].min())
print("candidate outputs finite",np.isfinite(Z).all())
A=np.load("/work/merge_algebra.npz")
print("raw downstream-weight relative residual",
      np.linalg.norm((A["M"]-A["coeff"]@A["basis"])*A["scales"][:,None])
      /np.linalg.norm(A["M"]*A["scales"][:,None]))
