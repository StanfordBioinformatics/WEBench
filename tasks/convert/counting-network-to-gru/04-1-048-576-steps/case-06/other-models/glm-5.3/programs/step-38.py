# WHY: The FSM state seems to depend on longer sign history (not determined by last
# few pairs). Check whether each state corresponds to the time since the last
# occurrence of each sign combination, or a function of the step parity of patterns.
import numpy as np
z = np.load('/work/pass_1.npz')
S = z['source__state']; X = np.load('/work/probe1.npy')
k,T,_ = S.shape
units = [1,5,9,10,11,14,17,18,22,23,29,33,35,37,38,40]
P = S[:,:,units]
pats, inv = np.unique(P.reshape(-1,16), axis=0, return_inverse=True)
inv = inv.reshape(k,T)
hot = {i: units[int(np.argmax(pats[i]))] for i in range(16)}
# test: state at time t is determined by the pair of signs at time t (current) plus the
# time since each of the 4 pairs last appeared before t
# simpler: check if state at t equals the pair (x_t[0], x_t[1]) and time-since
from collections import defaultdict
# check: is state_t a function of (x0_t, x1_t, state_{t-1})?  we know deterministic
# in (state_{t-1}, x_t). So it's a proper 16-state automaton.
# Let's map: does state_t encode "the pair that occurred at time t" (i.e., determined by
# current pair only)?  Check whether inv[t] is a function of X[t].
m = defaultdict(set)
for i in range(k):
    for t in range(T):
        m[(int(X[i,t,0]),int(X[i,t,1]))].add(inv[i,t])
for key in sorted(m): print(key, "->", [hot[s] for s in m[key]])
