# WHY: Recover exact weight-only scaling, rank truncation, bias-shift, and row-mixing relationships.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A,B,D1,D2=(Z[k] for k in ("A","B","D1","D2"))
np.set_printoptions(precision=7,suppress=True,linewidth=180)
def relation(X,Y):
    scale=np.vdot(X,Y)/np.vdot(Y,Y)
    return float(scale), float(np.linalg.norm(X-scale*Y))
for i,j in [(0,3),(1,7),(4,9),(5,8)]:
    print("D1 relation",i,j,relation(D1[i],D1[j]))
    print("D2 relation weights",i,j,relation(D2[i][:,:128],D2[j][:,:128]))
print("D2 1 vs7 residual biases")
s,e=relation(D1[1],D1[7]); R=D2[1]-s*D2[7]
print(s, "weight residual",np.linalg.norm(R[:,:128]),"bias",R[:,-1])
print("D2 9 vs5")
s,e=relation(D2[9][:,:128],D2[5][:,:128]); R=D2[9]-s*D2[5]
print(s,e,"bias residual",R[:,-1])
# Baseline second-head repair extracted by removing the small explicit bias damage from candidate 5.
E2=D2[5].copy()
E2[[0,5,9,11],-1] += .225
print("D2 9 vs clean baseline",relation(D2[9],E2))
for j in [4,5,8,9]:
    R=D2[j]-E2
    print("j",j,"relative to clean baseline, row norms",np.linalg.norm(R,axis=1),"bias",R[:,-1])
    # Compare differences to existing output-row contrasts.
    bbase=B+E2
    for k in np.where(np.linalg.norm(R,axis=1)>1e-7)[0]:
        best=[]
        for l in range(12):
            if l==k: continue
            rr=bbase[l]-bbase[k]
            c=np.dot(R[k],rr)/np.dot(rr,rr)
            err=np.linalg.norm(R[k]-c*rr)
            best.append((err,l,c))
        print("row",k,"best row-mix",min(best))
np.savez("/work/relations.npz",E2=E2)
