# WHY: Offline recount (no network runs) of argmax agreement and logit RMS fidelity for every candidate/probe
# set from the saved pass files (with correct key names), plus analytic DC/bias diagnostics of the Wiener conv1.
import numpy as np
base = np.load('/work/base.npz')
P = {i: np.load('/work/pass_%d.npz' % i) for i in [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]}
for i in [2,4,5,6,7,8,10,11,12,14,15]:
    print(i, list(P[i].keys()))
