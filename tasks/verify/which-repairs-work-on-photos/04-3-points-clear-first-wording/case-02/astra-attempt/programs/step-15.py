# WHY: Check inactive-coordinate provenance and finer rational interpolation scales in candidate 4.
import numpy as np
np.set_printoptions(precision=12,suppress=True,linewidth=170)
F=np.load("/work/heads.npz"); R=np.load("/work/reference.npz")
A,B=F["A"],F["B"]
for j in [1,2,4,5,7]:
    a=A+F[f"D{j}_1"]; b=B+F[f"D{j}_2"]
    print("\ncandidate",j)
    for col in [60,107,16,34,39,90]:
        scale=np.vdot(b[:,col],B[:,col])/np.vdot(B[:,col],B[:,col])
        print("output col",col,"scale",scale,"residual",np.linalg.norm(b[:,col]-scale*B[:,col]))
    for row in [60,107]:
        d=F[f"D{j}_1"][row]; r=R["R1"][row]
        print("first-layer row",row,"vs reference delta coefficient",np.vdot(d,r)/np.vdot(r,r),
              "cosine",np.vdot(d,r)/np.linalg.norm(d)/np.linalg.norm(r))
def err(x):
    sp=np.maximum(np.abs(np.spacing(x.astype(np.float32)).astype(float)),1e-16)
    z=np.abs(x-x.astype(np.float32).astype(float))/sp
    return np.mean(z),np.mean(z<1e-5)
D=F["D4_2"]
alphas=set()
for base in [.125,.25,.3125,.5,.625,.78125,1,1.25,1.6,2,2.5]:
    for n in range(1,401):
        alphas.add(base*n/100)
vals=sorted((err(B+D/alpha)[0],alpha,err(B+D/alpha)[1]) for alpha in alphas)
print("\nCandidate4 rational-scale best",vals[:20])
# Test whether its hidden inactive columns share a common interpolation amount.
for col in [60,107]:
    z=F["D4_2"][:,col]; ref=R["R2"][:,col]
    alpha=np.vdot(z,ref)/np.vdot(ref,ref)
    print("cand4 cold-column rollback scale",col,alpha,"relative residual",np.linalg.norm(z-alpha*ref)/np.linalg.norm(z))
