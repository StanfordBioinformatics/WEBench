# WHY: Examine repair directions and group-specific scaling using only tensor algebra.
import numpy as np
z=np.load("/work/heads.npz"); A=z["A"]; B=z["B"]; D1=z["D1"]; D2=z["D2"]
np.set_printoptions(precision=5,suppress=True,linewidth=200)
groups=[[0,5,7,10],[1,2,6,11],[3,4,8,9]]
for i,j in [(9,6),(1,5)]:
    print("\nRows",i,"to",j)
    for c in range(12):
        a=D2[i,c,:-1]; b=D2[j,c,:-1]
        t=np.dot(a,b)/np.dot(a,a)
        print(c,"delta scale",round(t,6),"residual",round(np.linalg.norm(b-t*a),6),"bias residual",round(D2[j,c,-1]-t*D2[i,c,-1],6))
u,s,v=np.linalg.svd(D1[0],full_matrices=False)
v=v[0]
if v[-1]<0:v=-v
p=A@v; q=D1[0]@v; r=D1[3]@v
print("\nRank-one direction bias coordinate",v[-1],"nonbias mean",v[:-1].mean())
print("Weight-direction projection norms source, cand0 delta, cand3 delta",np.linalg.norm(p),np.linalg.norm(q),np.linalg.norm(r))
print("Cosine cand0 vs cand3 left projections",np.dot(q,r)/np.linalg.norm(q)/np.linalg.norm(r))
print("Source fc1 bias norm",np.linalg.norm(A[:,-1]))
print("Columns: hidden unit, source projection, cand0 projection update, cand3 projection update, source fc2 column mean, norm")
for i in np.argsort(np.abs(q))[::-1][:35]:
    print(i, np.round([p[i],q[i],r[i],B[:,i].mean(),np.linalg.norm(B[:,i])],5))
print("\nCandidate3 layer1 fit with source top singular basis:")
ua,sa,va=np.linalg.svd(A,full_matrices=False)
print("D3 vs source SVD diagonal",np.diag(ua.T@D1[3]@va.T)[:20])
print("D3 top left/right alignment with source",np.linalg.svd(D1[3],full_matrices=False)[0][:,:12].T@ua[:,:12])
print("\nFc2 update column means")
for j in [0,1,2,3,7,8,9]:
    for g in groups:
        print(j,g,"norm",np.linalg.norm(D2[j,g]),"mean direction norm",np.linalg.norm(D2[j,g].mean(axis=0)))
print("\nD1 candidate2 residual singular spectrum after .98/.8 candidate0")
R=D1[2]-(.98/.8)*D1[0]
print(np.linalg.svd(R,compute_uv=False)[:16])
for k in [1,3,7,9]:
    print("residual cosine with",k, np.vdot(R,D1[k])/np.linalg.norm(R)/np.linalg.norm(D1[k]))
