# WHY: Assess robustness of the weight-only class decomposition to partial negative-path attenuation and regularisation.
import numpy as np, collections
z=np.load("/work/weights.npz"); p=np.load("/work/padding_analysis.npz")
n=np.load("/work/fold_nuisance.npz")
C=z["fc2_w"]-z["fc2_w"].mean(0); F=z["fc1_w"]; B=p["B"]
e=p["b"]+p["A"]@(np.full(96,.6)+n["0.3"]); e-=e.mean()
def leak(x,a): return np.maximum(x,0)+a*np.minimum(x,0)
counts=collections.Counter()
for g5 in [0,.5,1]:
    print("\nconv5 reverse attenuation",g5,"rows head attenuation; columns conv6 attenuation 0,.25,.5,.75,1")
    for gh in [0,.25,.5,.75,1]:
        line=[]
        for g6 in [0,.25,.5,.75,1]:
            V=leak(leak(leak(C,gh)@F,g6)@B,g5)
            V-=V.mean(0); V-=V.mean(1,keepdims=True)
            V/=np.linalg.norm(V,axis=1)[:,None]
            coef=np.linalg.solve(V@V.T+.1*np.eye(16),V@e)
            pick=tuple(sorted(np.argsort(coef)[:3]))
            counts[pick]+=1
            line.append(pick)
        print(gh,line)
print("\nCounts",counts)
print("\nSigned-path ridge sensitivity:")
for ridge in [.001,.01,.03,.1,.3,1,3]:
    V=C@F@B; V-=V.mean(0); V-=V.mean(1,keepdims=True)
    V/=np.linalg.norm(V,axis=1)[:,None]
    coef=np.linalg.solve(V@V.T+ridge*np.eye(16),V@e)
    print(ridge,np.argsort(coef)[:5].tolist(),np.round(coef,3))
