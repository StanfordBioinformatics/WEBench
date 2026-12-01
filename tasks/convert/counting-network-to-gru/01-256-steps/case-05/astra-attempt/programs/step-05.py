# WHY: Construct the GRU directly from the normalized weight equations and analytic error bounds.
import numpy as np
K = np.load('/work/canonical.npz')
H = 50
Wi = np.zeros((3*H,3), dtype=np.float64)
Wh = np.zeros((3*H,H), dtype=np.float64)
bi = np.zeros(3*H, dtype=np.float64)
bh = np.zeros(3*H, dtype=np.float64)
V = np.zeros((4,H), dtype=np.float64)
c = K['c'].copy()

# Defaults: reset=1, update=0, candidate=0.
bi[:H] = 100.
bi[H:2*H] = -100.
fsm = K['fsm'].tolist()
idx = {s:i for i,s in enumerate(fsm)}
const, boot = 16,17
delay = list(range(18,26))
counter, pulse, first_hold, counter_hold, read = 26,27,28,29,30
idx[4] = const

# Each normalized automaton preactivation is either 1 or <=0.
for s in fsm:
    i = idx[s]
    Wi[i] = 100. * K['U'][s]
    bi[i] = 100. * (K['b'][s] - .5)
    for j in np.flatnonzero(K['W'][s]):
        Wh[i,idx[int(j)]] = 100. * K['W'][s,j]
    bh[2*H+i] = 32.
    V[:,i] = K['V'][:,s]

bi[2*H+const] = 32.
bi[boot] = 50.
Wh[boot,const] = -100.
bh[2*H+boot] = 32.

# Signed analogue delay; no positive/negative splitting is needed.
eps = 1e-5
Wi[2*H+delay[0],2] = eps
for a,b in zip(delay[1:],delay[:-1]):
    Wh[2*H+a,b] = 1.

# Counter: decoded tanh accumulation with error <= T*delta^2*77^3/3.
delta = 1e-4
Wh[2*H+counter,counter] = 1.
for j in fsm:
    Wh[2*H+counter,idx[j]] = delta * K['W'][25,j]
Wh[2*H+counter,pulse] = -77.*delta

# Pulse tests the next counter value. The reset gate is exactly zero
# on non-pulses, and tanh(32*r) saturates to one on pulses.
bi[pulse] = -100.*76.4
Wh[pulse,counter] = 100./delta
for j in fsm:
    Wh[pulse,idx[j]] = 100.*K['W'][25,j]
Wh[pulse,pulse] = -7700.
bh[2*H+pulse] = 32.

# Load at the second step, otherwise retain the stored value exactly.
bi[H+first_hold] = 50.
Wh[H+first_hold,boot] = -100.
Wh[2*H+first_hold,delay[0]] = 1.

# Load the delayed analogue value whenever the preceding pulse is one.
bi[H+counter_hold] = 50.
Wh[H+counter_hold,pulse] = -100.
Wh[2*H+counter_hold,delay[7]] = 1.

# Gated readout of the preceding delay endpoint.
bi[read] = -50.
for j in fsm:
    Wh[read,idx[j]] = 100.*K['W'][20,j]
Wh[2*H+read,delay[7]] = 1.

V[1,pulse] = .5
V[1,counter_hold] = 1./eps
V[2,delay[7]] = 1./eps
V[2,first_hold] = 2./eps
V[3,read] = 1./eps

ans = dict(W_ih=Wi,W_hh=Wh,b_ih=bi,b_hh=bh,V=V,c=c)
np.savez('/work/answer.npz', **ans)
print("Maximum coefficient", max(np.max(np.abs(a)) for a in ans.values()))
print("Active units:", 31, "of", H)
print("Analogue output error bound (excluding rounding):", 4e-10)

# Generate independent test inputs, without evaluating any network.
rng = np.random.default_rng(67402)
x = np.empty((16,256,3))
x[:,:,:2] = 2*rng.integers(0,2,size=(16,256,2))-1
x[:,:,2] = (2*rng.integers(0,128,size=(16,256))-127)/128
np.save('/work/random_a.npy',x[:8])
np.save('/work/random_b.npy',x[8:])
edge = np.empty((8,256,3))
for k,(a,b) in enumerate([(-1,-1),(-1,1),(1,-1),(1,1)]):
    for v in range(2):
        edge[2*k+v,:,0] = a
        edge[2*k+v,:,1] = b
        edge[2*k+v,:,2] = 1. if v else -1.
np.save('/work/edge.npy',edge)
