# WHY: Recover patch moment estimates from weight/BN equations only, and inspect camera observability.
import numpy as np
np.set_printoptions(precision=6, suppress=True, linewidth=150)
A = np.asarray(W["conv1_w"]).reshape(96,12)
v = np.asarray(W["bn1_var"])
m = np.asarray(W["bn1_mean"])
H = np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],dtype=float)/2
B = A.reshape(96,3,4) @ H.T
bases = []
names = []
for f in range(4):
    for c in range(3):
        for d in range(c,3):
            Q = np.zeros((3,3))
            Q[c,d]=1
            Q[d,c]=1
            bases.append(np.kron(Q,np.outer(H[f],H[f])))
            names.append((f,c,d))
bases=np.array(bases)
D = np.einsum("oi,kij,oj->ok",A,bases,A)
for method in ["absolute","relative"]:
    scale=np.ones(96) if method=="absolute" else v
    theta=np.linalg.lstsq(D/scale[:,None],v/scale,rcond=None)[0]
    C=np.einsum("k,kij->ij",theta,bases)
    print("\n",method, "relative RMS residual", np.sqrt(np.mean(((D@theta-v)/v)**2)))
    for f in range(4):
        T=np.kron(np.eye(3),H[f:f+1])
        F=T@C@T.T
        print("mode",f,"eigenvalues",np.linalg.eigvalsh(F),"\n",F)
    if method=="relative":
        np.savez("/work/moment_analysis.npz", C=C,H=H,bases=bases,theta=theta)
mu3=np.linalg.lstsq(A.reshape(96,3,4).sum(axis=2),m,rcond=None)[0]
mu12=np.linalg.lstsq(A,m,rcond=None)[0]
print("\nstationary mean",mu3,"RMS residual",np.sqrt(np.mean((A@np.repeat(mu3,4)-m)**2)))
print("unrestricted mean",mu12.reshape(3,4),"RMS residual",np.sqrt(np.mean((A@mu12-m)**2)))
R=W["cam_resp"][:,:,0,:].reshape(4,3)
print("four filter responses:\n",R)
print("row sums",R.sum(axis=1))
print("constant-cell inverse:\n",np.linalg.pinv(R))
