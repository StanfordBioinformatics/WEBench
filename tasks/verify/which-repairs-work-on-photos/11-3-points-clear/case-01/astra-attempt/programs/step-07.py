# WHY: Analyze update directions derived from weights, including projections of update matrices only; this does not compute network activations.
import numpy as np
z=np.load("/work/weight_analysis.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
u4,s4,v4=np.linalg.svd(D1[4],full_matrices=False)
q=v4[0]
if q[-1]<0:q=-q
print("rank-one direction 4, normalized last coordinate",q/q[-1])
reference=D1[5]@q
for j in range(10):
    r=D1[j]@q
    print("D1 update projection",j,"norm",np.linalg.norm(r),
          "relative to reference",np.vdot(r,reference)/np.vdot(reference,reference),
          "cosine",np.vdot(r,reference)/(np.linalg.norm(r)*np.linalg.norm(reference)))
for j in [0,1,3,4,5,6,7,8]:
    Y=D2[j]
    norms=np.linalg.norm(Y,axis=1)
    print("\nD2 row cosines",j,"\n",Y@Y.T/np.outer(norms,norms))
    u,s,v=np.linalg.svd(Y,full_matrices=False)
    print("leading right-direction last coordinates",v[:5,-1])
    print("leading right-direction mean/std",[(r[:-1].mean(),r[:-1].std()) for r in v[:5]])
for i,j in [(1,3),(1,4),(3,4),(7,4),(5,4),(5,3)]:
    ui,si,vi=np.linalg.svd(D1[i],full_matrices=False)
    uj,sj,vj=np.linalg.svd(D1[j],full_matrices=False)
    print("D1 top direction comparison",i,j,
          "left cosine",ui[:,0]@uj[:,0],"right cosine",vi[0]@vj[0])
