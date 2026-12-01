# WHY: Analyze singular-vector alignment and class-group weight contrasts, without computing activations.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
z=np.load("/work/heads.npz")
A,B,D1,D2,H1,H2=[z[k] for k in ["A","B","D1","D2","H1","H2"]]
groups=[[0,1,3,4],[2,7,8,10],[5,6,9,11]]
P=np.zeros((12,12))
for g in groups: P[np.ix_(g,g)]=.25
Q=np.eye(12)-P
print("source output biases",B[:,-1])
for name,M in [("source A",A),("source B",B)]:
    u,s,v=np.linalg.svd(M,full_matrices=False)
    print(name, "singular values",s[:20])
u,s,v=np.linalg.svd(A,full_matrices=False)
for i in range(10):
    du,ds,dv=np.linalg.svd(D1[i],full_matrices=False)
    print("\nCandidate",i)
    print("D1 alignment with source singular modes (first 5x5):\n",(u[:,:5].T@D1[i]@v[:5].T))
    print("D1 top left vector range/positive fraction",du[:,0].min(),du[:,0].max(),np.mean(du[:,0]>0))
    print("D1 top right vector range/positive fraction",dv[0].min(),dv[0].max(),np.mean(dv[0]>0))
    print("fc2 row norms",np.linalg.norm(H2[i,:,:-1],axis=1))
    print("D2 row norms",np.linalg.norm(D2[i],axis=1))
    print("D2 group norm",np.linalg.norm(P@D2[i]),"contrast norm",np.linalg.norm(Q@D2[i]))
    print("D2 group-vs-contrast cosine to source",
          np.sum((P@D2[i])*(P@B))/(np.linalg.norm(P@D2[i])*np.linalg.norm(P@B)+1e-30),
          np.sum((Q@D2[i])*(Q@B))/(np.linalg.norm(Q@D2[i])*np.linalg.norm(Q@B)+1e-30))
print("\nSource row norms",np.linalg.norm(B[:,:-1],axis=1))
print("D1 scaling 0/4",np.vdot(D1[0],D1[4])/np.vdot(D1[4],D1[4]))
print("D1 scaling 5/3",np.vdot(D1[5],D1[3])/np.vdot(D1[3],D1[3]))
print("D2 scaling 3/5, 6/5",[np.vdot(D2[i],D2[5])/np.vdot(D2[5],D2[5]) for i in [3,6]])
