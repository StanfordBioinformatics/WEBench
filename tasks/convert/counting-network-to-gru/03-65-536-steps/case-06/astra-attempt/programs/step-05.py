# WHY: Construct the GRU from the normalized weight equations and compute analytic error bounds.
import numpy as np, json
D = np.load("/work/canonical.npz")
A, B, b, C = D["W"], D["U"], D["b"], D["V"]
H = 45
G = 128.0
K = float(2**20)
delta = 2.0**-13
eps = 2.0**-18

auto = [1,5,9,10,11,14,17,18,22,23,29,33,35,37,38,40]
mapping = {old:new for new,old in enumerate(auto)}
one, startup = 16,17
count1,pulse1,count2,pulse2 = 18,19,20,21
d1,d2,d3,read,first,hold1,hold2 = 22,23,24,25,26,27,28
mapping[12] = one

Wih = np.zeros((3*H,3), dtype=np.float64)
Whh = np.zeros((3*H,H), dtype=np.float64)
bih = np.zeros(3*H, dtype=np.float64)
bhh = np.zeros(3*H, dtype=np.float64)
V = np.zeros((4,H), dtype=np.float64)
bih[:H] = G       # default r = 1
bih[H:2*H] = -G   # default z = 0

# Each normalized automaton ReLU is binary; threshold its preactivation at 1/2.
for old in auto:
    j = mapping[old]
    Wih[j] = G*B[old]
    for k in np.flatnonzero(A[old]):
        assert int(k) in mapping
        Whh[j,mapping[int(k)]] = G*A[old,k]
    bih[j] = G*(b[old]-.5)
    bhh[2*H+j] = 32.
    V[:,j] = C[:,old]

# The constant and one-step startup pulse.
bih[2*H+one] = 32.
bih[startup] = G*.5
Whh[startup,one] = -G
bhh[2*H+startup] = 32.

event_old = [int(k) for k in np.flatnonzero(A[41]) if k not in (32,41)]
assert all(k in auto and A[41,k] == 1 for k in event_old)
event1 = [mapping[k] for k in event_old]

# Store a modulo count, resetting on the same step that emits its pulse.
# Freeze between events, preventing horizon-dependent tanh contraction.
for count,pulse,modulus,events in [
    (count1,pulse1,85,event1),
    (count2,pulse2,109,[pulse1])
]:
    threshold = K*delta*(modulus-.5)
    bih[count] = threshold
    Whh[count,count] = -K
    bih[pulse] = -threshold
    Whh[pulse,count] = K
    for e in events:
        Whh[count,e] = -K*delta
        Whh[pulse,e] = K*delta
        Whh[H+count,e] = -G
        Whh[2*H+count,e] = delta
    bih[H+count] = G*.5
    Whh[2*H+count,count] = 1.
    bhh[2*H+pulse] = 32.
V[:,pulse1] = C[:,32]
V[:,pulse2] = C[:,8]

# Three signed delay stages.
Wih[2*H+d1,2] = eps
Whh[2*H+d2,d1] = 1.
Whh[2*H+d3,d2] = 1.
assert np.array_equal(C[:,2], -C[:,3])
V[:,d3] = C[:,3]/eps

# Gated read of the third delay stage.
read_events = [int(k) for k in np.flatnonzero(A[4]) if k != 3]
assert read_events == [1,10,22,23]
bih[read] = -G*.5
for k in read_events:
    Whh[read,mapping[k]] = G
Whh[2*H+read,d3] = 1.
assert np.array_equal(C[:,13], -C[:,4])
V[:,read] = C[:,4]/eps

# Combine each positive/negative storage and load pair into one signed hold.
for dest,trigger,src,out_old in [
    (first,startup,d1,24),
    (hold1,pulse1,d2,0),
    (hold2,pulse2,d2,15)
]:
    bih[H+dest] = G*.5
    Whh[H+dest,trigger] = -G
    Whh[2*H+dest,src] = 1.
    V[:,dest] = C[:,out_old]/eps

for positive,negative in [
    ([24,28],[27,7]), ([0,25],[36,39]), ([15,30],[20,19])
]:
    for i in positive:
        assert np.array_equal(C[:,i], C[:,positive[0]])
    for i in negative:
        assert np.array_equal(C[:,i], -C[:,positive[0]])

tensors = dict(W_ih=Wih,W_hh=Whh,b_ih=bih,b_hh=bhh,V=V,c=D["c"].copy())
for key,a in tensors.items():
    assert a.dtype == np.float64 and np.isfinite(a).all()
    assert np.max(np.abs(a)) <= 2**20
np.savez("/work/answer.npz", **tensors)
np.savez("/work/design_parameters.npz", auto=np.array(auto), eps=eps, delta=delta)

# Bound contraction using 0 <= u-tanh(u) <= u^3/3, not network execution.
for M in [85,109]:
    n = M-1
    count_error = delta**2 * (n*(n+1)/2)**2 / 3
    margin = K*delta*(.5-count_error)
    print("modulus",M,"count-error bound",count_error,
          "rollover logit margin",margin)
    assert margin > 40
depths = {d3:3, read:4, first:2, hold1:3, hold2:3}
output_bound = sum(np.abs(V[:,j]*eps)*depth*eps**2/3
                   for j,depth in depths.items())
print("Analogue output error bounds (apart from roundoff):", output_bound)
print("Used units: 29; total units:", H)
print("Maximum absolute parameter:", max(np.max(np.abs(a)) for a in tensors.values()))
print("Counter event source indices:",event_old)
