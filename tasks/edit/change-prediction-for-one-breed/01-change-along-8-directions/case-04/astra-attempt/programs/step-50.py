# WHY: Summarize saved EXECUTE outputs, including per-photograph robustness; compute grading count thresholds.
import numpy as np
M=np.load("/work/measurements.npz")
p0=M["L"].argmax(1); ids=M["ids"]; breeds=M["breeds"]
for k,name in enumerate(("euclidean","angular","residual")):
    orig=np.load(f"/work/{name}_original_results.npz")["L"]
    aug=np.concatenate([
        np.load(f"/work/pass_{20+3*j+k}.npz")[name+"__outputs"] for j in range(8)
    ]+[np.load("/work/pass_44.npz")[name+"__outputs"]])
    L=np.concatenate([orig,aug]); p=L.argmax(1)
    np.savez(f"/work/{name}_all_results.npz",L=L,p=p)
    eligible=(breeds==3)&(p0==0)
    close=breeds<3
    unrelated=breeds>=4
    print("\n"+name)
    for label,mask,good in (
        ("eligible target",eligible,p==2),
        ("close retention",close,p==p0),
        ("unrelated retention",unrelated,p==p0)):
        print(label,int(np.sum(mask&good)),"/",int(np.sum(mask)))
    print("Target per original-photo id (success / eligible views):")
    for i in range(4):
        mask=(ids==i)&eligible
        print(i,int(np.sum(mask&(p==2))),"/",int(mask.sum()),
              "all-view edited predictions",p[ids==i].tolist())
    changed=(p!=p0)&(breeds!=3)
    print("Changed non-target photo IDs:",ids[changed].tolist())
    print("Changed non-target breeds:",breeds[changed].tolist())
    print("Original and mirrored unrelated changes:",
          [(int(i),int(np.sum(changed&(ids==i)))) for i in range(12,36)
           if np.any(changed&(ids==i))])
z=1.959964
def lower(k,n):
    return (k+z*z/2-z*np.sqrt(k*(n-k)/n+z*z/4))/(n+z*z)
print("\nRequired hidden-set successful/retained counts:")
for n,t in ((34,.5),(150,.85),(600,.95)):
    k=next(k for k in range(n+1) if lower(k,n)>=t)
    print(n,t,k,"lower bound",lower(k,n),"allowed failures",n-k)
