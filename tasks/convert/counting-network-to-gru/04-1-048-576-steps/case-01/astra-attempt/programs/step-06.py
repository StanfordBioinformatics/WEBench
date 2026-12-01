# WHY: Create a diagnostic-only analytic rewiring that exercises the unchanged slow-counter cell and its hold register more frequently.
import numpy as np, hashlib, json
path="/work/answer.npz"
before=hashlib.sha256(open(path,"rb").read()).hexdigest()
a={k:v.copy() for k,v in np.load(path).items()}
H=48
cs,fs,ff=20,21,19
K=float(2**20)
s=4.5e-5
M=176
# Replace only the slow counter's event h_fast_flag by (x[0]+1)/2.
a["W_hh"][H+cs,ff]=0.0
a["b_ih"][H+cs]=0.0
a["W_ih"][H+cs,0]=-50.0
a["W_hh"][fs,ff]=0.0
a["b_ih"][fs]=-K*s*(M-0.5)
a["W_ih"][fs,0]=K*s
np.savez("/work/counter_clock_probe.npz",**a)
assert hashlib.sha256(open(path,"rb").read()).hexdigest()==before
print("Diagnostic saved. Answer unchanged:",before)
