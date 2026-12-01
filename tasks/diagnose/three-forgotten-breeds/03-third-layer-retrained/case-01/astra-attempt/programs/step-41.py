# WHY: Compare weight-only class distinctiveness and conditional full-product norms; summarize completed probes without fitting.
import numpy as np
w=np.load("/work/weights.npz")
for level,M in [("fc2",w["fc2_w"]),("fc2_fc1",w["fc2_w"]@w["fc1_w"])]:
    M=M-M.mean(0)
    G=M@M.T;G/=np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:])
    print(level,"nearest other classes")
    for j in range(16):
        k=np.argsort(-G[j])[1]
        print(j,int(k),round(G[j,k],3),end="; ")
    print()
for name in ["signed","positive"]:
    q=np.load(f"/work/spatial_{name}_0.5.npz")["Q"].reshape(16,-1)
    t=np.load(f"/work/early_products_{name}.npz")["T1"].reshape(16,-1)
    sc=np.linalg.norm(q,axis=1);q=q/sc[:,None];t=t/sc[:,None]
    G=q@q.T;K=t@t.T
    print(name,"conditional pixel-coefficient norms")
    for lam in [.03,.1,.3,1.]:
        inv=np.linalg.inv(G+lam*np.eye(16))
        score=np.sqrt(np.diag(inv@K@inv)/np.diag(inv@G@inv))
        print(lam,np.round(score,3),np.argsort(score)[:6])
Y=np.stack([np.load(f"/work/pass_{p}.npz")["source__outputs"].reshape(16,16) for p in range(9,25)])
P=np.exp(Y-Y.max(2,keepdims=True));P/=P.sum(2,keepdims=True)
print("Complete first portrait bank: unit, intended wins/16, intended mean probability, max probability anywhere")
print(np.round(np.c_[np.arange(16),(Y.argmax(2)==np.arange(16)).sum(0),
 np.diagonal(P,axis1=1,axis2=2).mean(0),P.max((0,1))],3))
np.savez("/work/pet_results_complete.npz",Y=Y,P=P)
