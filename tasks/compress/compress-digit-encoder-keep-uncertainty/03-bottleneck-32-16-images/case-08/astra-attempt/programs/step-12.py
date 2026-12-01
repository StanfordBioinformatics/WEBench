# WHY: Analyze outputs already returned by EXECUTE and prepare fixed input-only
# robustness tests. This block neither runs a network nor modifies any candidate.
import numpy as np
f=np.load("/work/source_arrays.npz")
X=f["X_cal"]

# Four deterministic half-pixel translations, without wraparound.
shifted=[]
for i,x in enumerate(X.reshape(-1,8,8)):
    y=np.zeros_like(x)
    direction=i%4
    if direction==0: y[1:]=x[:-1]
    elif direction==1: y[:-1]=x[1:]
    elif direction==2: y[:,1:]=x[:,:-1]
    else: y[:,:-1]=x[:,1:]
    shifted.append(np.round(16*(.5*x+.5*y))/16)
np.save("/work/shifted.npy",np.array(shifted).reshape(16,64))

# These synthetic inputs use only the supplied summaries, not network results.
s=np.load("/work/summaries.npz")
C=np.load("/work/design_metrics.npz")["Cprior"]
ev,E=np.linalg.eigh(C)
rng=np.random.default_rng(712)
synthetic=s["mean"]+rng.standard_normal((16,64))@(E*np.sqrt(np.maximum(ev,0))).T
synthetic=np.round(16*np.clip(synthetic,0,1))/16
np.save("/work/synthetic.npy",synthetic)

source=np.load("/work/pass_1.npz")
T=source["source__outputs"]
decT=source["source__decoded"]
rt=np.sum((X-decT)**2,axis=1)
print("Source calibration logvariance mean per coordinate",T[:,8:].mean(axis=0))
print("Source mean-decoded squared error",rt.mean())
print("The following reconstruction numbers are for g(mu), not noisy reconstructions.")
for p,name in [(2,"gate_mean"),(3,"prior_gate_mean"),(4,"svd"),(5,"input"),(6,"head"),(7,"gate")]:
    z=np.load(f"/work/pass_{p}.npz")
    S=z[name+"__outputs"]
    dm=S[:,:8]-T[:,:8]
    dl=S[:,8:]-T[:,8:]
    K=(np.expm1(-dl)+dl+dm**2*np.exp(-S[:,8:])).sum(axis=1)/16
    dr=np.sum((X-z[name+"__decoded"])**2,axis=1)-rt
    print(name, "K mean",K.mean(),"K max",K.max(),"K values",np.round(K,6),
          "mean-decoded deterioration",dr.mean()/rt.mean(),
          "mu RMSE",np.sqrt(np.mean(dm*dm)),"logvar RMSE",np.sqrt(np.mean(dl*dl)))
