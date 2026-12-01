# WHY: Unmix class weight directions under legal label-mixture matrices and assess weight-geometry consistency.
import numpy as np, collections
D=np.load("/work/weights_copy.npz")
L=np.load("/work/law_maps.npz")
Q=np.load("/work/law_schemes.npz")
A=D["fc2_w"]; A=A-A.mean(0)
reps={"head":A,"head_product":A@D["fc1_w"]}
ix=np.triu_indices(8,1)
for rep,V in reps.items():
    print("\nREPRESENTATION",rep)
    for r in [.05,.15,.25,.35,.43]:
        best={}
        for sig,f,hi,prior in zip(Q["sigmas"],Q["maps"],Q["high"],Q["probs"]):
            mix=np.where(hi,1-r,r)
            M=np.diag(1-mix); M[np.arange(8),sig]+=mix
            E=np.linalg.solve(M.T,V)
            E-=E.mean(0)
            G=E@E.T
            C=G/np.sqrt(np.outer(np.diag(G),np.diag(G)))
            target=(L["species"]+L["semantic"])[ix].copy()
            target-=target.mean()
            obs=C[ix]; obs=obs-obs.mean()
            score=float(obs@target/np.linalg.norm(obs)/np.linalg.norm(target))
            ff=tuple(f)
            if ff not in best or score>best[ff][0]:
                best[ff]=(score,tuple(sig))
        print("minority coefficient",r)
        for f,(sc,sig) in sorted(best.items(),key=lambda kv:kv[1][0],reverse=True)[:5]:
            print("f",f,"score",round(sc,4),"sigma",sig)
