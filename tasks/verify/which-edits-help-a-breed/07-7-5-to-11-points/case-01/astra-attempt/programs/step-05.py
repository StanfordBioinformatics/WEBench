# WHY: Compare edits with weight-derived class directions and inspect sparse feature changes, without evaluating inputs.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
F=W["fc2_w"]; A=W["fc1_w"]; a=W["fc1_b"]
C=[8,17,3,15,19,14,18,1,16,2]
Fc=F-F.mean(axis=0)
for j,c in enumerate(C):
    D=W[f"edit{j}_dw"]; v=D[c]
    print("\nEDIT",j,"TARGET",c,"rivals",np.flatnonzero(np.linalg.norm(D,axis=1)>0))
    print("k, delta, F_target, centered F_target, F_max, argmax F, fc1 row sum")
    for k in np.argsort(np.abs(v))[-25:][::-1]:
        print(k,*np.round([v[k],F[c,k],Fc[c,k],F[:,k].max()],5),
              F[:,k].argmax(), round(A[k].sum(),3))
    for name,H in [
        ("positive_fc2",np.maximum(F,0)),
        ("positive_centered_fc2",np.maximum(Fc,0)),
        ("positive_centered_squared",np.maximum(Fc,0)**2),
        ("exp_fc2_10",np.exp(10*Fc)),
        ("exp_fc2_20",np.exp(20*Fc))]:
        u=H[c]; u=u/np.linalg.norm(u)
        effects=D@u
        rivals=np.flatnonzero((np.arange(20)!=c)&np.any(D!=0,axis=1))
        print(name,"target",round(effects[c],5),
              "other changed rows",[(int(r),round(effects[r],5)) for r in rivals])
