# WHY: Construct the GRU analytically from the normalized weights, without fitting or executing it.
import numpy as np, json
a = dict(np.load("/work/normalized.npz"))
H, K, eps = 48, 128.0, 2.0**-18
Wih = np.zeros((3*H,3), dtype=np.float64)
Whh = np.zeros((3*H,H), dtype=np.float64)
bih = np.zeros(3*H, dtype=np.float64)
bhh = np.zeros(3*H, dtype=np.float64)
V = np.zeros((4,H), dtype=np.float64)
# Default reset=1 and update=0.
bih[:H] = K
bih[H:2*H] = -K

auto = [4,8,11,12,16,17,22,23,25,29,31,35,39,40,45,46]
amap = {s:i for i,s in enumerate(auto)}
bits1, p1 = list(range(16,22)), 22
bits2, p2 = list(range(23,31)), 31
delay = list(range(32,38))
gated, hold0, hold1, hold2, clock, first = 38,39,40,41,42,43
mapping = dict(amap)
mapping[21] = clock

# A Boolean predicate L>0 is represented by r=sig(K*L), n=tanh(64*r).
# All constructed predicates have margin at least 1/2 on their discrete domain.
def boolean_unit(i, coeff, bias, inp=None):
    Whh[i,:] = 0
    Wih[i,:] = 0 if inp is None else K*np.asarray(inp)
    bih[i] = K*bias
    for j,w in coeff.items():
        Whh[i,j] += K*w
    bhh[2*H+i] = 64.0

for s,i in amap.items():
    coeff = {mapping[int(j)]:float(a["W"][s,j])
             for j in np.flatnonzero(a["W"][s])}
    boolean_unit(i, coeff, float(a["b"][s]-.5), a["U"][s])
    V[:,i] = a["V"][:,s]

boolean_unit(clock, {}, .5)         # 1 at every positive time
boolean_unit(first, {clock:-1}, .5) # 1 only at step 1

# E is the source counter's event: the sum of the indicated one-hot units.
event1 = {amap[s]:1.0 for s in [12,16,29,35,39,46]}
event2 = {p1:1.0}

def counter(bits, pulse, modulus, event):
    # Integer recurrence: C' = C + E - modulus*P; P'=1[C' = modulus].
    pc = {j:float(2**i) for i,j in enumerate(bits)}
    for j,w in event.items():
        pc[j] = pc.get(j,0.0)+w
    pc[pulse] = -float(modulus)
    boolean_unit(pulse, pc, -(modulus-.5))
    for i,j in enumerate(bits):
        # Update on a binary carry or on reset P=1.
        # L = E + sum(lower bits) + (i+1)P - (i+1/2).
        upd = dict(event)
        for lower in bits[:i]:
            upd[lower] = upd.get(lower,0.0)+1.0
        upd[pulse] = float(i+1)
        bih[H+j] = K*(i+.5)
        for q,w in upd.items():
            Whh[H+j,q] = -K*w
        if i == 0:
            # When P=0 and E=1, complement the bit.
            # When P=1, the result must be E, accounting for modulus parity.
            nc = {j:-2.0, pulse:float(2*(modulus%2)-1)}
            for q,w in event.items():
                nc[q] = nc.get(q,0.0)+w
            boolean_unit(j, nc, .5)
        else:
            # Complement on carry; clear on reset.
            boolean_unit(j, {j:-1.0,pulse:-1.0}, .5)

counter(bits1,p1,55,event1)
counter(bits2,p2,176,event2)
V[:,p1] = a["V"][:,1]
V[:,p2] = a["V"][:,47]

# Six signed delay cells; each transfer introduces only a bounded small-signal tanh error.
Wih[2*H+delay[0],2] = eps
for prev,cur in zip(delay[:-1],delay[1:]):
    Whh[2*H+cur,prev] = 1.0

# The source gated readout uses the union of these automaton states.
gate_sources = [11,12,17,35,39,40,45]
bih[gated] = -.5*K
for s in gate_sources:
    Whh[gated,amap[s]] = K
Whh[2*H+gated,delay[5]] = 1.0

# Each source pair (transient readout + delayed register) collapses to one hold cell.
for dest,src,load in [(hold0,delay[0],first),
                      (hold1,delay[4],p1),
                      (hold2,delay[0],p2)]:
    bih[H+dest] = .5*K
    Whh[H+dest,load] = -K
    Whh[2*H+dest,src] = 1.0

V[:,gated] = np.array([1.5,-2,0,0])/eps
V[:,delay[5]] = np.array([0,2,0,0])/eps
V[:,hold0] = np.array([0,2,0,0])/eps
V[:,hold1] = np.array([0,0,0,1])/eps
V[:,hold2] = np.array([2,.5,0,0])/eps

answer = dict(W_ih=Wih,W_hh=Whh,b_ih=bih,b_hh=bhh,V=V,c=a["c"].copy())
for name,arr in answer.items():
    assert arr.dtype == np.float64 and np.isfinite(arr).all()
    assert np.max(np.abs(arr)) <= 2**20
np.savez("/work/answer.npz", **answer)
design = dict(auto_source_indices=auto, counter1_bits=bits1, counter1_pulse=p1,
              counter2_bits=bits2,counter2_pulse=p2,delay=delay,gated=gated,
              hold0=hold0,hold1=hold1,hold2=hold2,clock=clock,first=first,
              epsilon=eps,gate_gain=K,unused=list(range(44,48)))
with open("/work/design.json","w") as f:
    json.dump(design,f,indent=2)
print("Wrote /work/answer.npz")
print("Used units: 44; unused zero units: 4")
print("Maximum coefficient:",max(np.max(np.abs(x)) for x in answer.values()))
# With |tanh(u)-u| <= |u|^3/3, the signed path lengths are 7,6,2,6,2.
path_lengths = {gated:7,delay[5]:6,hold0:2,hold1:6,hold2:2}
bound = sum(np.abs(V[:,i]*eps)*n*eps**2/3 for i,n in path_lengths.items())
print("Analytic per-output tanh error bounds (excluding roundoff):",bound)

# Generate public-law inputs only; no network is evaluated here.
rng = np.random.default_rng(20260301)
x = np.empty((8,4096,3),dtype=np.float64)
x[:,:,:2] = 2*rng.integers(0,2,size=(8,4096,2))-1
x[:,:,2] = (2*rng.integers(0,128,size=(8,4096))-127)/128
np.save("/work/test_public_law.npy",x)
