# WHY: Identify shared weight-edit templates and their algebraic alignment with the source head.
import numpy as np
Z=np.load("/work/weight_analysis.npz")
A1,A2,D1,D2=(Z[k] for k in ("A1","A2","D1","D2"))
np.set_printoptions(precision=4,suppress=True,linewidth=170)
def fit(X,Y):
    c=np.vdot(X,Y)/np.vdot(Y,Y)
    return c,np.linalg.norm(X-c*Y),np.linalg.norm(X-c*Y)/np.linalg.norm(X)
for i,k in [(3,1),(7,8),(4,9),(5,9),(0,9),(1,8),(2,8),(6,9)]:
    print(i,"relative to",k,"D1:",fit(D1[i],D1[k]),"D2:",fit(D2[i],D2[k]))
for j in [0,2,4,6,9]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("\nD1",j,"u statistics",u[:,0].min(),u[:,0].max(),np.mean(u[:,0]),"v stats",v[0].min(),v[0].max(),np.mean(v[0]),"vbias",v[0,-1])
    refs={"A1meanrows":A1.mean(axis=0),"A1bias":np.r_[np.zeros(128),1],
          "ones":np.r_[np.ones(128),0]}
    for key,r in refs.items(): print("right",key,np.dot(v[0],r)/np.linalg.norm(r))
    refs2={"ones":np.ones(128),"A1meanscols":A1.mean(axis=1),"A1bias":A1[:,-1],
           "A2meanrows":A2[:,:128].mean(axis=0)}
    for key,r in refs2.items():print("left",key,np.dot(u[:,0],r)/np.linalg.norm(r))
    print("left components",u[:20,0])
    print("right components",v[0,:20])
    print("source A1 projection relative norm",np.linalg.norm(A1@v[0])/np.linalg.norm(A1))
    print("D1 fit source projection",fit(D1[j],np.outer(A1@v[0],v[0])))
    u2,s2,v2=np.linalg.svd(D2[j],full_matrices=False)
    print("D2 left top vectors\n",u2[:,:3])
    print("D2 per-class edit norms",np.linalg.norm(D2[j],axis=1))
print("\nA1 singulars",np.linalg.svd(A1,compute_uv=False)[:20])
print("A2 singulars",np.linalg.svd(A2,compute_uv=False))
