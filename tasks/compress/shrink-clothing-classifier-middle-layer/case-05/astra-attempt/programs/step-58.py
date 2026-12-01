# WHY: Compare saved measurements, select an existing candidate without modification,
# and verify its weight tensors and a conservative finite-output bound.
import numpy as np, json, shutil, hashlib
from scipy.special import logsumexp, softmax
def load(p):
    z=np.load("/work/pass_%d.npz"%p)
    return np.asarray(z[z.files[0]],dtype=np.float64)
t=np.concatenate([load(p) for p in [1,16,17,18,19]])
tp=t.argmax(axis=1)
pt=softmax(t,axis=1)
paths={
"00_raw_svd":[2,20,21,22,23],
"05_medium_spatial":[7,24,25,26,27],
"11_broad_norm_preserved":[13,28,29,30,31],
"13_broad_original_bias":[15,32,33,34,35],
"14_downstream_paths":[36,37,38,39,40],
"15_joint_path_norms":[41,42,43,44,45],
"16_correlated_upstream_paths":[46,47,48,49,50]
}
summary=[]
for name,passes in paths.items():
    y=np.concatenate([load(p) for p in passes])
    agree=(y.argmax(axis=1)==tp)
    kl=np.mean(np.sum(pt*(t-logsumexp(t,axis=1,keepdims=True)-y+logsumexp(y,axis=1,keepdims=True)),axis=1))
    nll=np.mean(logsumexp(y,axis=1)-y[np.arange(len(t)),tp])
    n=len(t); p=agree.mean(); z=1.959963984540054
    den=1+z*z/n
    cen=(p+z*z/(2*n))/den
    rad=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    row=dict(name=name,matches=int(agree.sum()),n=n,agreement=float(p),
             KL=float(kl),NLL=float(nll),Wilson95=[float(cen-rad),float(cen+rad)])
    summary.append(row)
    print(row)
# Select only among unchanged files already evaluated on the same 80 inputs.
best=max(summary,key=lambda r:(r["matches"],-r["NLL"]))
src="/work/"+best["name"]+".npz"
shutil.copyfile(src,"/work/answer.npz")
with open("/work/final_comparison.json","w") as f:
    json.dump(dict(candidates=summary,selected=best["name"]),f,indent=2)
a=np.load("/work/answer.npz")
assert set(a.files)=={"A","B","b2p"}
for k,shape in [("A",(128,6)),("B",(6,128)),("b2p",(128,))]:
    assert a[k].shape==shape and a[k].dtype==np.float64 and np.isfinite(a[k]).all()
w=np.load("/work/source_weights.npz")
bound1=np.linalg.norm(w["W1"],2)*(100*np.sqrt(784))+np.linalg.norm(w["b1"])
bound2=np.linalg.norm(a["A"],2)*np.linalg.norm(a["B"],2)*bound1+np.linalg.norm(a["b2p"])
bound3=np.linalg.norm(w["W3"],2)*bound2+np.linalg.norm(w["b3"])
print("selected:",src)
print("Conservative logit Euclidean-norm bound:",bound3)
print("unchanged original bias:",np.array_equal(a["b2p"],w["b2"]))
print("A B leading singular values:",np.linalg.svd(a["A"]@a["B"],compute_uv=False)[:8])
print("SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
