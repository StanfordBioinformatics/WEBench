# WHY: Invert relationships among supplied weight tensors to estimate a patch covariance.
# This uses only conv1 weights and stored BN parameters, with no images or network runs.
import numpy as np
W = dict(np.load("/work/source_weights.npz"))
A = W["conv1_w"].reshape(96,12)
m, v = W["bn1_mean"], W["bn1_var"]
np.set_printoptions(precision=6, suppress=True)
mu = np.linalg.lstsq(A,m,rcond=None)[0]
print("Unrestricted patch mean:\n",mu.reshape(3,4))
print("Mean equation relative residual:",np.linalg.norm(A@mu-m)/np.linalg.norm(m))
T = np.kron(np.eye(3),np.ones((4,1)))
mu_rgb = np.linalg.lstsq(A@T,m,rcond=None)[0]
print("Stationary RGB mean:",mu_rgb)
print("Stationary mean relative residual:",np.linalg.norm(A@T@mu_rgb-m)/np.linalg.norm(m))
# An orthonormal basis for constant, horizontal, vertical, and diagonal spatial modes.
H = np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],dtype=float)/2
basis = []
for s in range(4):
    for c in range(3):
        for d in range(c,3):
            B = np.zeros((3,3))
            B[c,d]=B[d,c]=1
            basis.append(np.kron(B,np.outer(H[s],H[s])))
basis = np.array(basis)
D = np.einsum("oi,kij,oj->ok",A,basis,A)
out = {"mu":mu, "mu_rgb":mu_rgb, "H":H, "basis":basis}
for name,weight in [("absolute",np.ones(96)),("relative",1/v)]:
    theta = np.linalg.lstsq(D*weight[:,None],v*weight,rcond=None)[0]
    C = np.einsum("k,kij->ij",theta,basis)
    err = D@theta-v
    print("\n",name,"covariance inversion:")
    print("Relative RMS equation error:",np.sqrt(np.mean((err/v)**2)))
    print("Covariance eigenvalues:",np.linalg.eigvalsh(C))
    for s in range(4):
        E=np.kron(np.eye(3),H[s][:,None])
        block=E.T@C@E
        print("Spatial mode",s,"color covariance:\n",block)
        print("eigenvalues:",np.linalg.eigvalsh(block))
    out["C_"+name]=C
np.savez("/work/moment_analysis.npz",**out)
