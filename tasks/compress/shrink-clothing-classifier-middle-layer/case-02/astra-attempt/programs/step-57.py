# WHY: Summarize saved EXECUTE measurements and verify the submitted tensors and domain-wide magnitude bounds.
import numpy as np, json, hashlib
def load(p,key):
    with np.load(f"/work/pass_{p}.npz") as f:
        return np.asarray(f[key+"__outputs"],dtype=np.float64)
s0=np.concatenate([load(p,"source") for p in range(1,6)])
y0=np.concatenate([load(p,"raw_gate") for p in range(6,11)])
s1=np.concatenate([load(p,"source") for p in (48,49,50)])
y1=np.concatenate([load(p,"answer") for p in (48,49,50)])
def stats(s,y):
    n=len(s); k=int(np.sum(s.argmax(1)==y.argmax(1)))
    p=k/n; z=1.959963984540054
    den=1+z*z/n
    center=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return {"n":n,"agreements":k,"agreement":p,
            "wilson95":[center-half,center+half],
            "all_outputs_finite":bool(np.isfinite(y).all())}
report={"comparison80":stats(s0,y0),"disjoint_confirmation":stats(s1,y1),
        "all_selected_evaluations":stats(np.concatenate([s0,s1]),np.concatenate([y0,y1]))}
print(json.dumps(report,indent=2))
with np.load("/work/answer.npz") as q:
    assert set(q.files)=={"A","B","b2p"}
    A,B,b=q["A"],q["B"],q["b2p"]
    assert A.shape==(128,6) and B.shape==(6,128) and b.shape==(128,)
    assert all(v.dtype==np.float64 and np.isfinite(v).all() for v in (A,B,b))
    print("shapes/dtypes:",[(v.shape,str(v.dtype)) for v in (A,B,b)])
    print("product numerical rank:",np.linalg.matrix_rank(A@B,tol=1e-8))
    assert all(np.isfinite(v.astype(np.float32)).all() for v in (A,B,b))
    z=np.load("/work/source_weights.npz")
    infmat=lambda M:np.abs(M.astype(np.float64)).sum(axis=1).max()
    first_bound=100*infmat(z["W1"])+np.max(np.abs(z["b1"]))
    second_bound=infmat(A)*infmat(B)*first_bound+np.max(np.abs(b))
    logit_bound=infmat(z["W3"])*second_bound+np.max(np.abs(z["b3"]))
    print("conservative absolute logit bound:",float(logit_bound))
    report["conservative_logit_bound"]=float(logit_bound)
report["answer_sha256"]=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
with open("/work/final_report.json","w") as f:
    json.dump(report,f,indent=2)
