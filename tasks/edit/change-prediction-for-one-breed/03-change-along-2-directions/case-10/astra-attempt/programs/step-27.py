# WHY: Construct the stated analytic projection gate from summary statistics, without a regression objective or behavioral search.
import numpy as np
ws=np.load("/work/weights.npz")
s=np.load("/work/source_measurements.npz")
G=s["G"]
breeds=s["breeds"].astype(int)
aug=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__features"]
                    for i in range(5,23)]).reshape(36,8,128)
views=np.concatenate([G[:,None,:],aug],axis=1)
mu_t=views[breeds==1].mean(axis=(0,1))

# Equal weight for each of the fifteen protected breeds.
protected=[b for b in range(16) if b!=1]
breed_means=np.stack([views[breeds==b].mean(axis=(0,1)) for b in protected])
mu_n=breed_means.mean(axis=0)
S=np.zeros((128,128),dtype=np.float64)
for b in protected:
    centered=views[breeds==b].reshape(-1,128)-mu_n
    S += centered.T@centered/(15*len(centered))

# Fixed isotropic shrinkage sets a geometric metric; no labels are regressed.
ridge=np.trace(S)/128
metric=S+ridge*np.eye(128)
contrast=mu_t-mu_n
key=np.linalg.solve(metric,contrast)
key/=contrast@key
offset=-key@((mu_t+mu_n)/2)

A,b,C=ws["fc1_w"],ws["fc1_b"],ws["fc2_w"]
row=55
assert np.all(C[3,row]>C[:3,row])
gain=1e4
U=np.zeros((128,2),dtype=np.float64)
V=np.zeros((2,129),dtype=np.float64)
U[row,0]=1.
V[0,:128]=gain*key-A[row]
V[0,128]=gain*offset-b[row]
assert np.isfinite(U).all() and np.isfinite(V).all()
assert max(abs(U).max(),abs(V).max())<=1e6
np.savez("/work/answer.npz",U=U,V=V)
np.savez("/work/design_summary.npz",mu_t=mu_t,mu_n=mu_n,
         covariance=S,key=key,offset=offset,ridge=ridge,gain=gain,row=row)
print("Replaced row:",row)
print("Outgoing weights:",C[:,row])
print("Summary norms:",np.linalg.norm(mu_t),np.linalg.norm(mu_n))
print("Fixed covariance ridge:",ridge)
print("Edit rank: 1; maximum factor magnitude:",max(abs(U).max(),abs(V).max()))
x=np.load("/work/examples.npy")
for j,(lo,hi) in enumerate([(0,16),(16,32),(32,36)]):
    np.save(f"/work/eval_{j}.npy",x[lo:hi])
