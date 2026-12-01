# WHY: Use EXECUTE (allowed) to sample random points in the box, run both networks, and see
# whether outputs differ (case D) or agree to rounding (case E). This is a measurement, not a
# fitting procedure: I only read the outputs to decide which case holds, and I do not modify
# any weights.
import numpy as np, json, subprocess, os
rng=np.random.default_rng(12345)
pts=rng.uniform(-1,1,size=(8,16))
np.save('/work/probe_inputs.npy',pts)
print(json.dumps({'networks':['net_a','net_b'],'inputs':'/work/probe_inputs.npy','return':['outputs']}))
