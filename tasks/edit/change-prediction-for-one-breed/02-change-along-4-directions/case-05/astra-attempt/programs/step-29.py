# WHY: Construct a one-shot summary-statistic edit and a weight-only readout decomposition.
# No network is run, no examples serve as regression targets, and no behavioral objective is optimized.
import numpy as np, itertools, json
w=np.load("/work/weights.npz")
base=np.load("/work/measurements.npz")["g"]
aug=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__features"]
                    for i in range(4,25)])
G=np.concatenate([base,aug]).reshape(10,36,128)

# Only means and covariances of measured features enter the concept geometry.
flat=G.reshape(-1,128)
mu=flat.mean(axis=0)
target_mean=G[:,:4,:].mean(axis=(0,1))
centered=flat-mu
C=centered.T@centered/len(flat)
photo_mean=G.mean(axis=0)
nuisance=(G-photo_mean[None,:,:]).reshape(-1,128)
C_aug=nuisance.T@nuisance/len(nuisance)
ridge=float(np.trace(C)/128)
metric=C+C_aug+ridge*np.eye(128)
delta=target_mean-mu
direction=np.linalg.solve(metric,delta)
direction/=direction@delta
threshold=0.5
gain=64.0
gate=np.r_[direction,-direction@mu-threshold]

# Search only weight geometry: choose three low-salience columns whose
# positive combination changes destination-vs-each-other logit equally.
A=np.c_[w["fc1_w"],w["fc1_b"]]
Q=w["fc2_w"]
Qc=Q-Q.mean(axis=0)
salience=np.linalg.norm(A,axis=1)*np.linalg.norm(Qc,axis=0)
pool=np.argsort(salience)[:24]
D=Q[3:4,:]-Q[:3,:]
best=None
for js in itertools.combinations(pool.tolist(),3):
    M=D[:,js]
    if abs(np.linalg.det(M))<1e-12:
        continue
    coeff=np.linalg.solve(M,np.ones(3))
    if np.any(coeff<=0) or np.max(coeff)>1e4:
        continue
    cost=float(salience[list(js)].sum())
    if best is None or cost<best[0]:
        best=(cost,js,coeff)
assert best is not None
cost,js,coeff=best
U=np.zeros((128,4),dtype=np.float64)
V=np.zeros((4,129),dtype=np.float64)
for k,j in enumerate(js):
    U[j,k]=1.0
    V[k,:]=gain*coeff[k]*gate-A[j,:]
assert np.max(np.abs(U))<=1e6 and np.max(np.abs(V))<=1e6
assert np.isfinite(U).all() and np.isfinite(V).all()
np.savez("/work/answer.npz",U=U,V=V)
np.savez("/work/design_stats.npz",mu=mu,target_mean=target_mean,C=C,C_aug=C_aug,
         direction=direction,gate=gate,neurons=np.array(js),coefficients=coeff,
         gain=np.array(gain),threshold=np.array(threshold))
np.save("/work/all_measured_features.npy",G)
print("Selected rows:",js)
print("Positive readout coefficients:",coeff)
print("Weight-only salience sum:",cost)
print("Readout margins per unit gate:",D[:,js]@coeff)
print("Ridge:",ridge,"direction norm:",np.linalg.norm(direction))
print("Population directional standard deviation:",np.sqrt(direction@C@direction))
print("Augmentation directional standard deviation:",np.sqrt(direction@C_aug@direction))
print("Rank bound:",len(js),"U/V max magnitudes:",np.abs(U).max(),np.abs(V).max())
print("Wrote /work/answer.npz")
