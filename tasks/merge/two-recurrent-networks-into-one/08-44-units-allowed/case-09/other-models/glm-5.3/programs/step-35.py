# WHY: Final independent evaluation of the candidate (third fresh seed): E_j, F_j and
# per-sequence spread, plus a pooled delta-method upper-end estimate with all 15 sequences.
import numpy as np
d3=np.load("/work/pass_3.npz"); d4=np.load("/work/pass_4.npz")
pooled={"A":[],"B":[]}
for tag,d in [("val1",d3),("val2",d4)]:
    YA=d["A__outputs"]; YB=d["B__outputs"]; Ym=d["answer__outputs"]
    for j,(Ysrc,nm) in enumerate([(YA,"A"),(YB,"B")]):
        Yhat=Ym[:,:,4*j:4*j+4]
        num=np.sum((Yhat-Ysrc)**2); den=np.sum((Ysrc-Ysrc.reshape(-1,4).mean(0))**2)
        E=np.sqrt(num/den)
        Ys4=Ysrc[:,192:,:]; Yh4=Yhat[:,192:,:]
        F=np.sqrt(np.sum((Yh4-Ys4)**2)/np.sum((Ys4-Ys4.reshape(-1,4).mean(0))**2))
        print(f"{tag} {nm}: E={E:.4e} F={F:.4e}")
        pooled[nm].append((Ysrc,Yhat))
for nm in ["A","B"]:
    N_i=[];D_i=[]
    for Ysrc,Yhat in pooled[nm]:
        for i in range(5):
            Ys=Ysrc[i]; Yh=Yhat[i]; ybar=Ys.mean(0)
            N_i.append(np.sum((Yh-Ys)**2)); D_i.append(np.sum((Ys-ybar)**2))
    N_i=np.array(N_i);D_i=np.array(D_i)
    R=N_i.sum()/D_i.sum()
    Rhat=N_i.mean()/D_i.mean(); nobs=len(N_i)
    cov=np.cov(np.stack([N_i,D_i]))
    grad=np.array([1/D_i.mean(), -N_i.mean()/D_i.mean()**2])
    se=np.sqrt(grad@cov@grad/nobs)
    print(f"pooled {nm}: R={R:.5e}  E={np.sqrt(R):.4f}  upper-end E (256 seqs) ≈ {np.sqrt(R+1.96*se*np.sqrt(nobs/256)):.4f}")
