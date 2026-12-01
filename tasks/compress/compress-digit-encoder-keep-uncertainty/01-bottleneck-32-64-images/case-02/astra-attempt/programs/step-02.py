# WHY: Construct a fixed bank of rank-32 designs from weights and permitted input summary statistics; no network evaluations or behavioral fitting.
import numpy as np, json
from scipy.linalg import null_space

z=np.load("/work/source_arrays.npz")
st=np.load("/work/input_stats.npz")
W0=z["W"]; M=z["M"]; L=z["L"]
mean=st["mean"]; cov=st["cov"]; second=st["second"]
n=64; r=32
H=M.T@M+L.T@L
H2=M.T@M+4*(L.T@L)
metrics={
    "uniform":np.eye(128),
    "diagonal":np.diag(np.diag(H)),
    "coupled":H+np.diag(np.diag(H)),
    "strong":4*H+np.diag(np.diag(H)),
    "logvar":H2+np.diag(np.diag(H2))
}
metrics={k:v/(np.trace(v)/128) for k,v in metrics.items()}

def roots(C):
    e,F=np.linalg.eigh(C)
    assert e.min()>0
    return (F*np.sqrt(e))@F.T, (F/np.sqrt(e))@F.T

def covariance(alpha):
    return ((1-alpha)*cov+alpha*np.diag(np.diag(cov))
            +np.outer(mean,mean)+2e-4*np.eye(64))

def compress(Wmat,C,Q,rank):
    S,Si=roots(C)
    B=S@Wmat.T@Q@Wmat@S
    _,F=np.linalg.eigh((B+B.T)/2)
    F=F[:,-rank:][:,::-1]
    U=Wmat@S@F
    V=F.T@Si
    # Balance individual factors without changing the product.
    scale=np.sqrt(np.linalg.norm(V,axis=1)/np.maximum(np.linalg.norm(U,axis=0),1e-30))
    return U*scale,V/scale[:,None]

manifest=[]
def save(name,U,V,description):
    path="/work/"+name+".npz"
    assert U.shape==(128,32) and V.shape==(32,64)
    assert np.isfinite(U).all() and np.isfinite(V).all()
    assert max(abs(U).max(),abs(V).max())<1e6
    np.savez(path,U=U.astype(np.float64),V=V.astype(np.float64))
    E=W0-U@V
    print(name, "weight_error",round(np.linalg.norm(E),5),
          "second_moment_error",round(np.trace(E@second@E.T),6))
    manifest.append({"name":name,"path":path,"design":description})

for metric in ["uniform","diagonal","coupled","strong"]:
    for alpha in [.05,.20,.50]:
        name=f"{metric}_{int(100*alpha):02d}"
        U,V=compress(W0,covariance(alpha),metrics[metric],r)
        save(name,U,V,{"metric":metric,"covariance_shrinkage":alpha})
for alpha in [.05,.20,.50]:
    U,V=compress(W0,covariance(alpha),metrics["logvar"],r)
    save(f"logvar_{int(100*alpha):02d}",U,V,
         {"metric":"logvar","covariance_shrinkage":alpha})

A,s,B=np.linalg.svd(W0,full_matrices=False)
save("plain_svd",A[:,:r]*np.sqrt(s[:r]),np.sqrt(s[:r,None])*B[:r],
     {"metric":"unweighted weight SVD"})

v=mean/np.linalg.norm(mean)
P=null_space(v[None,:])
U1,V1=compress(W0@P,P.T@covariance(.20)@P,metrics["coupled"],31)
U=np.column_stack((W0@v,U1))
V=np.vstack((v,V1@P.T))
save("mean_exact",U,V,{"metric":"coupled","covariance_shrinkage":.20,
                     "constraint":"preserve input mean direction exactly"})
assert np.linalg.norm((W0-U@V)@mean)<1e-10

U,V=compress(W0,covariance(1.0),metrics["coupled"],r)
save("coupled_100",U,V,{"metric":"coupled","covariance_shrinkage":1.0})

with open("/work/candidates.json","w") as f: json.dump(manifest,f,indent=2)
X=z["X_cal"]
for start in range(0,64,16):
    np.save(f"/work/cal_{start:02d}_{start+16:02d}.npy",X[start:start+16])
for start in range(0,64,8):
    np.save(f"/work/cal_{start:02d}_{start+8:02d}.npy",X[start:start+8])
print("Saved",len(manifest),"fixed candidates and calibration input batches.")
