# WHY: Construct the GRU analytically from the normalized recurrences and prepare verification inputs.
import numpy as np, json
B = dict(np.load("/work/normalized_source.npz"))
H = 44
P = {
    "W_ih": np.zeros((3*H,3), dtype=np.float64),
    "W_hh": np.zeros((3*H,H), dtype=np.float64),
    "b_ih": np.zeros(3*H, dtype=np.float64),
    "b_hh": np.zeros(3*H, dtype=np.float64),
    "V": np.zeros((4,H), dtype=np.float64),
    "c": B["c"].copy()
}
wi,wh,bi,bh = (P[k] for k in ["W_ih","W_hh","b_ih","b_hh"])
bi[:H] = 64.0                     # default r = 1
bi[H:2*H] = -64.0                 # default z = 0

source_edges = [0,16,18,21,22,25,26,28,31,36,37,40]
edge_index = {s:i for i,s in enumerate(source_edges)}
groups_source = {
    "A": [0,16,21,25,28,31],
    "B": [18,22],
    "C": [26,36,37,40]
}
groups = {k:[edge_index[s] for s in v] for k,v in groups_source.items()}
predecessor = {
    0:"C",16:"A",18:"A",21:"C",22:"C",25:"B",
    26:"B",28:"A",31:"B",36:"B",37:"A",40:"C"
}
K = 128.0
for src,i in edge_index.items():
    # The transition condition is previous_group + signed_input_sum/2 > 1.5.
    wi[i] = K*B["U"][src]
    bi[i] = -1.5*K
    g = predecessor[src]
    if g == "C":
        # C is the initial state and thereafter the complement of A and B.
        bi[i] += K
        wh[i,groups["A"]+groups["B"]] = -K
    else:
        wh[i,groups[g]] = K
    bh[2*H+i] = 32.0              # n = tanh(32*r), giving exact 0 or 1
    P["V"][:,i] = B["V"][:,src]

counter, pulse, clock, boot = 12,13,14,15
delay = list(range(16,22))
gated_read, first_hold, counter_hold = 22,23,24
scale_counter = 1e-4
scale_analog = 4e-6

# Counter candidate: scaled (old_count + old_A - 64*old_pulse).
wh[2*H+counter,counter] = 1.0
wh[2*H+counter,groups["A"]] = scale_counter
wh[2*H+counter,pulse] = -64.0*scale_counter

# Pulse detects an unwrapped next count of 64.
threshold_gain = 1e6
bi[pulse] = -63.5*scale_counter*threshold_gain
wh[pulse,counter] = threshold_gain
wh[pulse,groups["A"]] = scale_counter*threshold_gain
wh[pulse,pulse] = -64.0*scale_counter*threshold_gain
bh[2*H+pulse] = 32.0
P["V"][:,pulse] = B["V"][:,32]

# Constant clock and first-step pulse.
bi[2*H+clock] = 32.0
bi[boot] = K/2
wh[boot,clock] = -K
bh[2*H+boot] = 32.0

# Signed analogue delay: d_j(t) approximates scale_analog*x[t-j,2].
wi[2*H+delay[0],2] = scale_analog
for j in range(1,6):
    wh[2*H+delay[j],delay[j-1]] = 1.0
P["V"][:,delay[5]] = B["V"][:,9]/scale_analog

# Gated six-step delayed read uses the previous automaton group B.
bi[gated_read] = -K/2
wh[gated_read,groups["B"]] = K
wh[2*H+gated_read,delay[5]] = 1.0
P["V"][:,gated_read] = B["V"][:,30]/scale_analog

# Sample-and-hold: z=0 on a load pulse and z=1 otherwise.
for unit,trigger,value in [
    (first_hold,boot,delay[0]),
    (counter_hold,pulse,delay[1])
]:
    bi[H+unit] = K/2
    wh[H+unit,trigger] = -K
    wh[2*H+unit,value] = 1.0
P["V"][:,first_hold] = B["V"][:,5]/scale_analog
P["V"][:,counter_hold] = B["V"][:,2]/scale_analog

np.savez("/work/answer.npz", **P)
mapping = {
    "source_edges": source_edges, "groups": groups,
    "counter":counter, "pulse":pulse, "clock":clock, "boot":boot,
    "delay":delay, "gated_read":gated_read, "first_hold":first_hold,
    "counter_hold":counter_hold, "scale_counter":scale_counter,
    "scale_analog":scale_analog
}
with open("/work/design.json","w") as f:
    json.dump(mapping,f,indent=2)

# Input generation only: no source or candidate is executed here.
rng = np.random.default_rng(624031)
x = np.empty((8,256,3), dtype=np.float64)
x[:,:,:2] = 2*rng.integers(0,2,size=(8,256,2))-1
x[:,:,2] = (2*rng.integers(0,128,size=(8,256))-127)/128
np.save("/work/verification_random.npy",x)

u = x.copy()
patterns = [
    [(1,1)], [(1,-1)], [(-1,1)], [(-1,-1)],
    [(1,1),(-1,-1)], [(1,-1),(-1,1)],
    [(1,1),(1,-1),(-1,-1),(-1,1)],
    [(-1,1),(1,1),(1,-1)]
]
for k,pattern in enumerate(patterns):
    u[k,:,:2] = np.array([pattern[t%len(pattern)] for t in range(256)])
u[0,:,2] = 1.0
u[1,:,2] = -1.0
u[2,:,2] = np.where(np.arange(256)%2, -1.0, 1.0)
np.save("/work/verification_structured.npy",u)

print("Saved /work/answer.npz; 25 active coordinates, 19 unused coordinates.")
print("Maximum tensor magnitude:", max(np.abs(v).max() for v in P.values()))
print("Analogue readout L1 coefficient bound:",
      np.abs(P["V"][:,delay+[gated_read,first_hold,counter_hold]]*scale_analog).sum(axis=1))
print("Conservative analogue readout error bound:",
      7*scale_analog**2/3 *
      np.abs(P["V"][:,delay+[gated_read,first_hold,counter_hold]]*scale_analog).sum(axis=1))
