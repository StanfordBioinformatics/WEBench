# WHY: Summarize saved EXECUTE results and verify weight/schema properties without evaluating a network.
import numpy as np, json, hashlib
N=2.777888055906951
def get(p,k):
    return np.load(f"/work/pass_{p}.npz")[k]
Y0=np.concatenate([get(p,"source__outputs") for p in [1,5,8,11,14]])
T0=np.concatenate([get(p,"cand_a12__outputs") for p in [2,6,9,12,15]])
Yv=np.concatenate([get(p,"source__outputs") for p in range(17,51,2)])
Tv=np.concatenate([get(p,"answer__outputs") for p in range(18,51,2)])
def wilson(k,n):
    z=1.96; ph=k/n
    center=(ph+z*z/(2*n))/(1+z*z/n)
    radius=z*np.sqrt(ph*(1-ph)/n+z*z/(4*n*n))/(1+z*z/n)
    return [float(center-radius),float(center+radius)]
reports={}
for label,Y,T in [("post_selection_validation",Yv,Tv),
                  ("all_measured",np.vstack((Y0,Yv)),np.vstack((T0,Tv)))]:
    es=np.mean((T-Y)**2,axis=1); er=np.sqrt(es)/N; n=len(es)
    agree=int(np.sum(T.argmax(1)==Y.argmax(1))); tails=int(np.sum(er>.1))
    report={
        "n":n,"relative_rms":float(np.sqrt(es.mean())/N),
        "relative_rms_95_upper":float(np.sqrt(es.mean()+1.96*es.std(ddof=1)/np.sqrt(n))/N),
        "agreements":agree,"agreement_wilson_95":wilson(agree,n),
        "tail_count":tails,"tail_wilson_95":wilson(tails,n),
        "max_relative_error":float(er.max()),
        "relative_error_quantiles":np.quantile(er,[.5,.9,.95,.99,1]).tolist()}
    reports[label]=report
    print(label,json.dumps(report,indent=2))
ans=np.load("/work/answer.npz")
original=np.load("/work/cand_a12.npz")
expected={"V":(84,128),"d":(84,),"C":(12,84),"e":(12,)}
assert set(ans.files)==set(expected)
for k,shape in expected.items():
    x=ans[k]
    assert x.shape==shape and x.dtype==np.float64
    assert np.isfinite(x).all() and np.max(np.abs(x))<=1e12
    assert np.array_equal(x,original[k])
    print(k,x.shape,x.dtype,"max abs",float(np.max(np.abs(x))))
Va,da=ans["V"][-12:],ans["d"][-12:]
lower=np.maximum(Va,0)@W["box_lo"]+np.minimum(Va,0)@W["box_hi"]+da
print("affine-unit global lower bounds",lower)
print("answer sha256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
with open("/work/final_measurements.json","w") as f:
    json.dump(reports,f,indent=2)
