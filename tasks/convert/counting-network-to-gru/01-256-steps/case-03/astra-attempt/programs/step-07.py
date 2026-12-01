# WHY: Measure the fixed candidate's errors using only states and outputs returned by EXECUTE.
import numpy as np, json
R=np.load("/work/pass_1.npz")
print("Saved keys:",R.files)
ys,yh=R["source__outputs"],R["answer__outputs"]
err=np.abs(yh-ys)
print("Maximum error:",err.max())
print("Per-output maxima:",err.max(axis=(0,1)))
print("Per-sequence maxima:",err.max(axis=(1,2)))
print("RMS error:",np.sqrt(np.mean(err**2)))
print("Steps exceeding 1e-4:",np.count_nonzero(np.any(err>1e-4,axis=2)))
D=json.load(open("/work/gru_design.json"))
hs,hg=R["source__state"],R["answer__state"]
q_source=hs[:,:,23]/16
q_gru=hg[:,:,D["counter"]]/D["counter_scale"]+41
p_source=hs[:,:,41]/4
p_gru=hg[:,:,D["pulse"]]/D["digital_amplitude"]
print("Measured counter error:",np.max(np.abs(q_gru-q_source)))
print("Measured pulse error:",np.max(np.abs(p_gru-p_source)))
print("Counter pulses per sequence:",np.sum(p_source,axis=1))
print("Second-counter pulse maximum:",np.max(hs[:,:,8]))
