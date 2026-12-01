# WHY: Solve the stated constrained weight-space projection and variance-matching equations; inspect their numerical conditioning without running a network.
import numpy as np
S = np.load("/work/source_arrays.npz")
T = np.load("/work/affine_camera.npz")
G = np.load("/work/operator_metrics.npz")
N,R,U = G["N"],G["R"],G["U"]
K = S["conv1_w"].reshape(32,45)
A = T["A"]
P = np.kron(np.eye(3),np.ones((1,15)))
Dcam = S["conv1_w"].sum((2,3))@A
# Minimum-metric-norm solution for the prescribed DC sums.
H = np.linalg.solve(N,P.T)
B = P@H
Ldc = H@np.linalg.solve(B,Dcam.T)
# Projection of the target convolution tensor into the zero-DC subspace.
Lls = np.linalg.solve(N,R@K.T)
V = Lls-H@np.linalg.solve(B,P@Lls)
target_var = np.einsum("oi,ij,oj->o",K,U,K)
dc_var = np.einsum("io,ij,jo->o",Ldc,N,Ldc)
v_var = np.einsum("io,ij,jo->o",V,N,V)
print("Minimum available variance margin:",np.min(target_var-dc_var))
if np.any(target_var<=dc_var) or np.any(v_var<=0):
    raise RuntimeError("The prescribed moment/DC constraints are infeasible.")
scale = np.sqrt((target_var-dc_var)/v_var)
L = (Ldc+V*scale).T
bias = S["conv1_b"]+K@np.kron(G["mu"],G["mbar"])-L@np.kron(G["mu_cam"],G["mbar"])
actual_var = np.einsum("oi,ij,oj->o",L,N,L)
cross = np.einsum("oi,ij,oj->o",L,R,K)
corr = cross/np.sqrt(target_var*actual_var)
plain = np.einsum("ocij,cd->odij",S["conv1_w"],A).reshape(32,45)
print("DC maximum error:",np.max(np.abs(L@P.T-Dcam)))
print("Variance relative error:",np.max(np.abs(actual_var/target_var-1)))
print("Maximum filter coefficient:",np.max(np.abs(L)))
print("Bias range:",bias.min(),bias.max())
for i in range(32):
    print(i,"metric corr %.4f"%corr[i], "nullspace gain %.3f"%scale[i],
          "norm / affine-only %.3f"%(np.linalg.norm(L[i])/np.linalg.norm(plain[i])))
names = [k for k in S.files if not k.startswith("cam_")]
ans = {k: np.array(S[k],dtype=np.float64) for k in names}
ans["conv1_w"] = L.reshape(32,3,3,5)
ans["conv1_b"] = bias
np.savez("/work/projected_candidate.npz",**ans)
np.savez("/work/projection_analysis.npz",
         correlation=corr,scale=scale,target_var=target_var,
         dc_var=dc_var,v_var=v_var,dc_component=Ldc,null_component=V)
