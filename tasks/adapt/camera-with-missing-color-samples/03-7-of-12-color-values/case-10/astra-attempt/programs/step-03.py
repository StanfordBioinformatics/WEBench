# WHY: Construct the covariance-based camera decoder using only supplied arrays,
# fold its affine map into conv1 and BN1, and check algebraic identities.
import numpy as np
Z = np.load("/work/source_arrays.npz")
P = np.load("/work/patch_statistics.npz")
F = Z["conv1_w"].reshape(96,12)
Sigma = P["full_relative"]
mu = P["mu_full"]
A = np.zeros((12,12))
for a in range(2):
    for b in range(2):
        s = 2*a+b
        for k in range(3):
            for c in range(3):
                A[4*k+s,4*c+s] = Z["cam_resp"][a,b,k,c]
observed = np.flatnonzero(np.linalg.norm(A,axis=1) > 0)
H = A[observed]
Dobs = np.linalg.solve(H@Sigma@H.T, H@Sigma).T
D = np.zeros((12,12))
D[:,observed] = Dobs
offset_camera = 2*(A@np.ones(12)-np.ones(12))
offset_decoder = mu-D@(A@mu+offset_camera)
Fnew = F@D
out = {k:np.array(Z[k],dtype=np.float64) for k in Z.files if k != "cam_resp"}
out["conv1_w"] = Fnew.reshape(96,3,2,2)
out["bn1_mean"] = Z["bn1_mean"] - F@offset_decoder
np.savez("/work/answer.npz", **out)
np.savez("/work/decoder.npz", A=A, D=D, b=offset_decoder,
         Sigma=Sigma, mu=mu, observed=observed)

R = Sigma-Sigma@H.T@np.linalg.solve(H@Sigma@H.T,H@Sigma)
R = (R+R.T)/2
loss = np.einsum("oi,ij,oj->o",F,R,F)
total = np.einsum("oi,ij,oj->o",F,Sigma,F)
print("Camera retained-measurement identity max error:",np.max(np.abs(H@Dobs-np.eye(7))))
print("Posterior covariance eigenvalues:",np.linalg.eigvalsh(R))
print("Unrecovered input variance fraction:",np.trace(R)/np.trace(Sigma))
print("First-filter unrecovered variance fraction quantiles:",
      np.quantile(loss/total,[0,.1,.25,.5,.75,.9,1]))
print("BN-standardised unrecovered SD quantiles:",
      np.quantile(np.abs(Z["bn1_g"])*np.sqrt(np.maximum(loss,0)/(Z["bn1_var"]+1e-5)),
                  [0,.25,.5,.75,.9,1]))
print("Posterior per-color spatial SD:\n",np.sqrt(np.maximum(np.diag(R),0)).reshape(3,2,2))
print("Decoder max abs coefficient:",np.max(np.abs(D)))
print("New conv1 max abs coefficient:",np.max(np.abs(Fnew)))
print("New BN1 mean range:",out["bn1_mean"].min(),out["bn1_mean"].max())
print("Saved /work/answer.npz; tensors:",len(out))
