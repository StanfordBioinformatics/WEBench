# WHY: Compare the source's outputs against the decoded mechanism: outputs 0,2,3 constant; output 1 = 0.5 - 0.09375*(1 + a_{t-7}) where a is the x[2] delay line. Also verify the automaton/counters are dead (constant units).
import numpy as np
z = np.load('/work/pass_1.npz')
y = z['source__outputs']; h = z['source__state']
x = np.load('/work/inputs_rand8x512.npy')
k, T, _ = y.shape
print("out0 unique:", np.unique(y[:,:,0]), "out2 unique:", np.unique(y[:,:,2]), "out3 unique:", np.unique(y[:,:,3]))
print("out1 first 12 steps, seq0:", y[0,:12,1])
a = x[:,:,2]
# predicted out1 = 0.5 - 0.09375*(1 + a_{t-7}) for t>=8 (and 0.40625 before)
pred = 0.5 - 0.09375*(1.0 + a)
d = np.full((k,T), 0.40625)
d[:,7:] = pred[:, :-7]
err = np.abs(y[:,:,1] - d)
print("out1 max err vs delay-7 model:", err.max(), "err at t<8:", err[:,:7].max(), "err t>=8:", err[:,7:].max())
# check unit 18 equals delayed a; check E units (2,7,11,20) constant
u18 = h[:,:,18]
print("unit18 == a_{t-7}? max err:", np.abs(u18[:,7:] - a[:,:-7]).max(), " first vals:", u18[0,:10])
for u in [2,7,11,20]:
    print("unit", u, "unique:", np.unique(h[:,:,u])[:8])
# check counters/SMH registers are constant
for u in [12,21,27,29,38,51,15,50,43,34,25,10,1,32,36]:
    print("unit", u, "min/max:", h[:,:,u].min(), h[:,:,u].max(), "n unique:", len(np.unique(h[:,:,u])))
