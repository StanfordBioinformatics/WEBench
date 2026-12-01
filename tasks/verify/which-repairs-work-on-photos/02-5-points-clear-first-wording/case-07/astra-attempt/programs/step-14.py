# WHY: Measure algebraic coupling between first- and second-layer edit directions, using matrix products only.
import numpy as np
D=np.load("/work/heads.npz")
A,B,DA,DB=[D[k] for k in ["A","B","DAs","DBs"]]
np.set_printoptions(precision=5,suppress=True,linewidth=150)
for j,alpha in [(6,.35),(3,3.1),(2,1.6375)]:
    u,s,v=np.linalg.svd(DA[j],full_matrices=False)
    u=u[:,0]; v=v[0]
    if v[:128].mean()<0: u=-u; v=-v
    db=DB[j]/alpha
    print("\nfamily",j,"first-layer singular value",s[0])
    print("source second-layer projection",B[:,:128]@u)
    print("second-layer edit projection",db[:,:128]@u)
    print("rank-one composition cross-term norm",
          np.linalg.norm((DB[j][:,:128]@u)[:,None]*(s[0]*v)[None,:]))
    print("full composition cross-term norm",np.linalg.norm(DB[j][:,:128]@DA[j]))
    vv=np.linalg.svd(DB[j],full_matrices=False)[2][0,:128]
    print("fc1 left / fc2 right cosine",np.dot(u,vv)/np.linalg.norm(vv))
# The additional full-rank first-layer correction in candidate4 relative to candidate6.
extra=DA[4]-DA[6]
print("\nAdditional fc1 family correction")
print("norm",np.linalg.norm(extra),"source-composed norm",np.linalg.norm(B[:,:128]@extra))
print("repaired-composed norms",[(j,np.linalg.norm((B+DB[j])[:,:128]@extra)) for j in [1,4,6,7]])
