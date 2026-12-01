# WHY: Final validation summary from saved EXECUTE outputs, plus tensor identity and format checks.
import numpy as np, json, hashlib
ys=[]; ps=[]
for i in range(2,50):
    r=np.load(f"/work/pass_{i}.npz")
    ys.append(r["source__outputs"])
    ps.append(r["candidate_rank10__outputs"])
r=np.load("/work/pass_50.npz")
ys.append(r["source__outputs"]); ps.append(r["answer__outputs"])
y=np.vstack(ys); p=np.vstack(ps)
N=2.46139150146327
err=np.sqrt(np.mean((p-y)**2,axis=1))/N
n=len(err); u=err**2
def wilson(k,n):
    zz=1.96; ph=k/n; den=1+zz*zz/n
    center=(ph+zz*zz/(2*n))/den
    radius=zz*np.sqrt(ph*(1-ph)/n+zz*zz/(4*n*n))/den
    return [max(0.,float(center-radius)),min(1.,float(center+radius))]
matches=int((y.argmax(1)==p.argmax(1)).sum())
tails=int((err>.1).sum())
summary={
    "execute_passes": "2-50",
    "distinct_calibration_vectors": n,
    "relative_rms": float(np.sqrt(u.mean())),
    "relative_rms_95_upper": float(np.sqrt(u.mean()+1.96*u.std(ddof=1)/np.sqrt(n))),
    "matches": matches,
    "agreement": matches/n,
    "agreement_wilson_95": wilson(matches,n),
    "tail_count": tails,
    "tail_wilson_95": wilson(tails,n),
    "max_relative_error": float(err.max())
}
print(json.dumps(summary,indent=2))
with open("/work/validation_summary.json","w") as f: json.dump(summary,f,indent=2)
a=np.load("/work/answer.npz"); candidate=np.load("/work/candidate_rank10.npz")
assert set(a.files)=={"V","d","C","e"}
for name,shape in [("V",(88,128)),("d",(88,)),("C",(12,88)),("e",(12,))]:
    v=a[name]
    assert v.shape==shape and v.dtype==np.float64
    assert np.isfinite(v).all() and np.abs(v).max()<=1e12
    assert np.array_equal(v,candidate[name])
    print(name,shape,v.dtype,"max magnitude",float(np.abs(v).max()))
print("Submission tensors exactly match fixed rank-10 candidate.")
print("File SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
