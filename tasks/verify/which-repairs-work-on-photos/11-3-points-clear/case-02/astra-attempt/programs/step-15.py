# WHY: Measure principal-angle relationships among update matrices, using only decompositions of weights.
import numpy as np
Z=np.load("/work/head_analysis.npz")
D1,D2=Z["D1"],Z["D2"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
svds=[np.linalg.svd(d,full_matrices=False) for d in D1]
for a,b in [(3,6),(3,7),(6,7),(3,1),(6,1),(7,1),(4,1)]:
    ua,sa,va=svds[a];ub,sb,vb=svds[b]
    ra=np.sum(sa>1e-9);rb=np.sum(sb>1e-9)
    print("pair",a,b,"ranks",ra,rb)
    print(" left-space cosines",np.linalg.svd(ua[:,:ra].T@ub[:,:rb],compute_uv=False))
    print(" right-space cosines",np.linalg.svd(va[:ra]@vb[:rb].T,compute_uv=False))
    print(" b fraction outside a left/right spans",
          np.linalg.norm(D1[b]-ua[:,:ra]@(ua[:,:ra].T@D1[b]))/np.linalg.norm(D1[b]),
          np.linalg.norm(D1[b]-(D1[b]@va[:ra].T)@va[:ra])/np.linalg.norm(D1[b]))
    print(" principal left dot",ua[:,0]@ub[:,0],"right dot",va[0]@vb[0])
print("candidate3 tail vs full rollback update")
tail=D1[3]-D1[8]
for j in [1,4,6,7,9]:
    print(j,"tail cosine",np.sum(tail*D1[j])/np.linalg.norm(tail)/np.linalg.norm(D1[j]))
