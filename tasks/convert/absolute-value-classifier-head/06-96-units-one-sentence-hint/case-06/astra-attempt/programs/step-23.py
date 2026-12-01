# WHY: Summarize only EXECUTE measurements and verify the final artifact without evaluating a network.
import numpy as np, json, hashlib
from pathlib import Path
N=2.140378189708433
def summarize(pass_numbers):
    sources=[];targets=[]
    for i in pass_numbers:
        p=np.load(f"/work/pass_{i}.npz")
        sources.append(p["source__outputs"])
        targets.append(p[("weighted13" if i<=2 else "answer")+"__outputs"])
    src=np.concatenate(sources);dst=np.concatenate(targets)
    e2=np.mean((dst-src)**2,axis=1)
    n=len(e2)
    return {
        "vectors":n,
        "relative_RMS":float(np.sqrt(e2.mean())/N),
        "RMS_upper_statistic":float(np.sqrt(e2.mean()+1.96*e2.std(ddof=1)/np.sqrt(n))/N),
        "maximum_relative_per_vector_RMS":float(np.sqrt(e2.max())/N),
        "class_agreements":int(np.sum(src.argmax(axis=1)==dst.argmax(axis=1))),
        "tail_events":int(np.sum(np.sqrt(e2)/N>.1))
    }
report={
    "random_calibration_passes_1_to_11":summarize(range(1,12)),
    "input_geometry_stress_passes_12_to_15":summarize(range(12,16)),
    "all_measured_vectors":summarize(range(1,16))
}
print(json.dumps(report,indent=2))
Path("/work/validation_report.json").write_text(json.dumps(report,indent=2))
final=np.load("/work/answer.npz")
original=np.load("/work/weighted13.npz")
assert set(final.files)=={"V","d","C","e"}
for name,shape in [("V",(96,128)),("d",(96,)),("C",(12,96)),("e",(12,))]:
    z=final[name]
    assert z.shape==shape and z.dtype==np.float64
    assert np.isfinite(z).all() and np.max(np.abs(z))<=1e12
    assert np.array_equal(z,original[name])
print("Schema, finiteness, bounds and unchanged-candidate checks passed.")
print("SHA256",hashlib.sha256(Path("/work/answer.npz").read_bytes()).hexdigest())
