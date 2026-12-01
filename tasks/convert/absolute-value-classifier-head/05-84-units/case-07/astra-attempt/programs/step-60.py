# WHY: Summarize only saved EXECUTE outputs and verify the submitted weight file,
# including analytic box bounds for its fixed-sign affine-carrier units.
import numpy as np, json, hashlib
from pathlib import Path
N=2.696576195974192
base=np.load("/work/paired_rank11_keep76.npz")
fresh_e=[]; fresh_ag=[]
for p in range(31,51):
    f=np.load(f"/work/pass_{p}.npz")
    s=f["source__outputs"]; t=f["answer__outputs"]
    fresh_e.extend(np.mean((t-s)**2,axis=1))
    fresh_ag.extend(s.argmax(axis=1)==t.argmax(axis=1))
fresh_e=np.array(fresh_e); fresh_ag=np.array(fresh_ag)
def wilson(k,n):
    z=1.96; p=k/n
    mid=(p+z*z/(2*n))/(1+z*z/n)
    rad=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [mid-rad,mid+rad]
def report(v,ag):
    n=len(v); tail=int(np.sum(v>(.1*N)**2))
    return {"n":n,"relative_RMS":float(np.sqrt(v.mean())/N),
            "RMS_95_upper_at_measured_n":float(np.sqrt(v.mean()+1.96*v.std(ddof=1)/np.sqrt(n))/N),
            "agreement_count":int(ag.sum()),"agreement_fraction":float(ag.mean()),
            "agreement_Wilson95":wilson(int(ag.sum()),n),
            "tail_count":tail,"tail_Wilson95":wilson(tail,n),
            "max_relative_error":float(np.sqrt(v.max())/N)}
all_e=np.r_[base["squared_errors"],fresh_e]
all_ag=np.r_[base["agreement"],fresh_ag]
reports={"fresh_passes_31_through_50":report(fresh_e,fresh_ag),
         "all_measured_final_candidate":report(all_e,all_ag)}
print(json.dumps(reports,indent=2))
Path("/work/measurement_summary.json").write_text(json.dumps(reports,indent=2))
ans=np.load("/work/answer.npz")
ref=np.load("/work/rank11_keep76.npz")
expected={"V":(84,128),"d":(84,),"C":(12,84),"e":(12,)}
assert set(ans.files)==set(expected)
for k,shape in expected.items():
    assert ans[k].shape==shape and ans[k].dtype==np.float64
    assert np.isfinite(ans[k]).all() and np.max(np.abs(ans[k]))<=1e12
    assert np.array_equal(ans[k],ref[k])
    print(k,"shape",ans[k].shape,"max_abs",float(np.max(np.abs(ans[k]))))
F=np.load("/work/source_arrays.npz")
L=ans["V"][-11:]; dl=ans["d"][-11:]
lower=np.maximum(L,0)@F["box_lo"]+np.minimum(L,0)@F["box_hi"]+dl
print("Carrier lower bounds:",lower)
assert lower.min()>.999999
print("Parameter count:",sum(ans[k].size for k in ans.files))
print("SHA256:",hashlib.sha256(Path("/work/answer.npz").read_bytes()).hexdigest())
