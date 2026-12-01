# WHY: Test weight-only class decompositions under channel preconditioning suggested by Adam and shared reverse-weight gate statistics.
import numpy as np
z=np.load("/work/weights.npz"); p=np.load("/work/padding_analysis.npz")
n=np.load("/work/fold_nuisance.npz")
C=z["fc2_w"]-z["fc2_w"].mean(0); F=z["fc1_w"]; B=p["B"]
e=p["b"]+p["A"]@(np.full(96,.6)+n["0.3"]); e-=e.mean()
D6=C@F
ph=(C>0).mean(0)
p6=(D6>0).mean(0)
p5=(D6@B>0).mean(0)
Vmodels={
"signed":C@F@B,
"shared":((C*ph)@F*p6)@B*p5,
"shared_no5":((C*ph)@F*p6)@B,
"poshead":np.maximum(np.maximum(C,0)@F,0)@B,
"posall":np.maximum(np.maximum(np.maximum(C,0)@F,0)@B,0)
}
binorm=np.sqrt((z["conv6_w"]**2).sum((0,2,3)))
for name,V in Vmodels.items():
  for pre in ["none","Bnorm","classrms"]:
    den=np.ones(128) if pre=="none" else (
        binorm if pre=="Bnorm" else np.sqrt(np.mean(V*V,axis=0)))
    den=den/(np.mean(den)+1e-12)
    for exponent in ([0] if pre=="none" else [.5,1.]):
        T=V/(den[None,:]**exponent+1e-12)
        T=T-T.mean(0); T-=T.mean(1,keepdims=True)
        T/=np.linalg.norm(T,axis=1)[:,None]
        coef=np.linalg.solve(T@T.T+.1*np.eye(16),T@e)
        print(name,pre,exponent,"lowest",np.argsort(coef)[:5].tolist(),
              "coefs",np.round(coef,2))
print("\nClass-template correlations for classes 2,4,5,9,12:")
for name,V in Vmodels.items():
    V=V-V.mean(0); V-=V.mean(1,keepdims=True)
    V/=np.linalg.norm(V,axis=1)[:,None]
    inds=[2,4,5,9,12]
    print(name,np.round((V@V.T)[np.ix_(inds,inds)],2))
