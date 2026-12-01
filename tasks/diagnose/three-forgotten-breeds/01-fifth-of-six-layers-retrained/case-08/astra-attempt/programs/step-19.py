# WHY: Decompose corrected conv5 weight discrepancies using only downstream weight templates.
import numpy as np
z=np.load("/work/weights.npz"); p=np.load("/work/padding_analysis.npz")
n=np.load("/work/fold_nuisance.npz")
C=z["fc2_w"]-z["fc2_w"].mean(0); F=z["fc1_w"]; B=p["B"]
V0=C@F@B; V1=np.maximum(np.maximum(C,0)@F,0)@B
Vs={"signed":V0,"pos5":np.maximum(V0,0),"poshead":V1,"posall":np.maximum(V1,0)}
for name,V in Vs.items():
    V-=V.mean(0); V-=V.mean(1,keepdims=True)
    V/=np.linalg.norm(V,axis=1)[:,None]
    scores=[]
    for lam in ["0.03","0.1","0.3","1.0","3.0"]:
        e=p["b"]+p["A"]@(np.full(96,.6)+n[lam])
        e-=e.mean()
        coef=np.linalg.solve(V@V.T+.1*np.eye(16),V@e)
        scores.append(coef)
    S=np.array(scores).T
    print("\n",name,"columns upstream lambda .03,.1,.3,1,3")
    print(np.round(S,3))
    print("lowest",[np.argsort(S[:,i])[:4].tolist() for i in range(S.shape[1])])
