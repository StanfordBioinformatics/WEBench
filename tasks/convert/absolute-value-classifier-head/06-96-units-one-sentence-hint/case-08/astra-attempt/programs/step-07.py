# WHY: Prepare fixed-candidate EXECUTE probes and analyze saved results and weight-derived error bounds only.
import numpy as np
import hashlib
S=W["src_W"]; b=W["src_b"]; A=W["src_A"]
Z=np.column_stack([S,b]); n=np.linalg.norm(Z,axis=1)
fs=np.load("/work/feature_stats.npz"); mu=fs["mean"]; cov=fs["cov"]
H=np.empty((129,129)); H[:128,:128]=cov+np.outer(mu,mu)
H[:128,128]=mu; H[128,:128]=mu; H[128,128]=1
def normH(z): return np.sqrt(max(float(z@H@z),0))
details=np.load("/work/design_details.npz")
bounds=[]
for i,j in details["regular"]:
    sg=np.sign(Z[i]@Z[j])
    M=.5*(np.outer(A[:,i],Z[i])+np.outer(A[:,j],sg*Z[j]))
    out=np.linalg.svd(M,full_matrices=False)[0][:,0]
    if out@A[:,i]<0: out=-out
    a=float(out@A[:,i]); aa=float(out@A[:,j])
    E1=A[:,i]-a*out; E2=A[:,j]-aa*out
    gap=min(a*n[i],aa*n[j])*normH(Z[i]/n[i]-sg*Z[j]/n[j])
    bounds.append(.5*(np.linalg.norm(E1)*normH(Z[i])+np.linalg.norm(E2)*normH(Z[j]))+gap)
print("scale-aware merged-pair moment bound, per-logit:",sum(bounds)/np.sqrt(12))
p=np.load("/work/pass_1.npz")
print("saved result keys",p.files)
src=p["source__outputs"]; dst=p["answer__outputs"]
err=np.sqrt(np.mean((src-dst)**2,axis=1))
print("first eight relative RMS:",np.sqrt(np.mean(err**2))/3.0045987948590565)
print("first eight agreement:",np.sum(src.argmax(1)==dst.argmax(1)),"/ 8")
rng=np.random.default_rng(731947)
idx=np.concatenate([np.arange(8),rng.choice(np.arange(8,512),size=392,replace=False)])
np.save("/work/probe_indices.npy",idx)
for batch in range(50):
    np.save(f"/work/probe_{batch:03d}.npy",W["calibration"][idx[8*batch:8*batch+8]])
print("fixed candidate SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
print("prepared 50 batches, 400 distinct calibration vectors")
