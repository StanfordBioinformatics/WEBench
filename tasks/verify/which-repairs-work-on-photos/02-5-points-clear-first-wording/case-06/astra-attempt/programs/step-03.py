# WHY: Analyze singular-vector alignment and exact relationships among weight edits, without evaluating a network.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
z=np.load("/work/heads.npz"); A,B,D,E=[z[k] for k in ["A","B","D","E"]]
for name,M,T in [("fc1",A,D),("fc2",B,E)]:
    u,s,vt=np.linalg.svd(M,full_matrices=False)
    print(name,"source singulars",s[:16])
    for j in range(10):
        ud,sd,vd=np.linalg.svd(T[j],full_matrices=False)
        print(j,"source cosine",np.vdot(M,T[j])/np.linalg.norm(M)/np.linalg.norm(T[j]),
              "leading left alignment",np.abs(u[:,:5].T@ud[:,0]),
              "leading right alignment",np.abs(vt[:5]@vd[0]),
              "bias edit norm",np.linalg.norm(T[j,:,-1]))
print("Proportionality of first-layer edits")
for j,k in [(1,3),(5,3),(6,8),(9,2),(0,4)]:
    c=np.vdot(D[j],D[k])/np.vdot(D[k],D[k])
    print(j,k,"scale",c,"residual norm",np.linalg.norm(D[j]-c*D[k]))
print("Proportionality of second-layer edits")
for j,k in [(1,3),(5,3),(6,8),(9,2),(7,0),(0,4)]:
    c=np.vdot(E[j],E[k])/np.vdot(E[k],E[k])
    print(j,k,"scale",c,"residual norm",np.linalg.norm(E[j]-c*E[k]))
print("cand9 minus cand2/0.85 per-row and bias")
R=E[9]-E[2]/.85
print(np.linalg.norm(R,axis=1),R[:,-1])
R=E[7]-E[0]
print("cand7 minus cand0 row norms and bias",np.linalg.norm(R,axis=1),R[:,-1])
print("Source fc1 biases",A[:,-1])
for j in [1,3,4,6,8]:
    ud,sd,vd=np.linalg.svd(D[j],full_matrices=False)
    print("D",j,"leading right min/max/mean/bias", vd[0].min(),vd[0].max(),vd[0].mean(),vd[0,-1],
          "leading left min/max/mean",ud[:,0].min(),ud[:,0].max(),ud[:,0].mean())
