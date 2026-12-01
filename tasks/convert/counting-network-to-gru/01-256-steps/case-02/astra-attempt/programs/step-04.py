# WHY: Construct the GRU directly from the normalized weights and analytic mechanisms.
# No network is run and no behavioral data is used to choose weights.
import numpy as np, json
A = np.load("/work/normalized.npz")
H = 51
P = {
    "W_ih": np.zeros((3*H,3), dtype=np.float64),
    "W_hh": np.zeros((3*H,H), dtype=np.float64),
    "b_ih": np.zeros(3*H, dtype=np.float64),
    "b_hh": np.zeros(3*H, dtype=np.float64),
    "V": np.zeros((4,H), dtype=np.float64),
    "c": A["c"].copy(),
}
wi, wh, bi, bh, vo = (P[k] for k in ("W_ih","W_hh","b_ih","b_hh","V"))
bi[:H] = 64.0       # Default reset = 1.
bi[H:2*H] = -64.0  # Default update = 0.

auto = [4,5,6,16,22,23,26,28,31,37,40,41,42,44,45,49]
mapping = {old:i for i,old in enumerate(auto)}
constant, initial_pulse = 16,17
mapping[2] = constant
counter1 = (18,19,20)
counter2 = (21,22,23)
delays = list(range(24,32))
gated_read = 32
holds = [33,34,35]
G, B = 128.0, 32.0

# Each automaton preactivation is integral and its ReLU is Boolean.
# A threshold at 1/2 therefore implements it exactly with saturated gates.
for old in auto:
    i = mapping[old]
    wi[i] = G*A["U"][old]
    bi[i] = G*(A["b"][old] - 0.5)
    for j in np.flatnonzero(A["W"][old]):
        wh[i,mapping[int(j)]] = G*A["W"][old,j]
    bh[2*H+i] = B
    vo[:,i] = A["V"][:,old]

bi[2*H+constant] = B
bi[initial_pulse] = G*0.5
wh[initial_pulse,constant] = -G
bh[2*H+initial_pulse] = B

# Counter encoding:
# decoded C = 8192*h_small - 1024*h_large
# updates use tanh(s*u), tanh(2*s*u), s=1/6144.
# F(u)=(8*tanh(s*u)-tanh(2*s*u))/(6*s) is 1-Lipschitz,
# and |F(u)-u| <= (8/15)*s**4*|u|**5.
s = 1.0/6144.0
decode = np.array([8192.0,-1024.0])
pulse_gain = 100.0
event = np.zeros(H, dtype=np.float64)
for old in auto:
    event[mapping[old]] = A["W"][33,old]
assert set(event).issubset({0.0,1.0})
for (small,large,pulse), period, drive in [
    (counter1,139,event),
    (counter2,69,np.eye(H,dtype=np.float64)[counter1[2]]),
]:
    expr = drive.copy()
    expr[small] += decode[0]
    expr[large] += decode[1]
    expr[pulse] -= period
    wh[2*H+small] = s*expr
    wh[2*H+large] = (2*s)*expr
    wh[pulse] = pulse_gain*expr
    bi[pulse] = -pulse_gain*(period-0.5)
    bh[2*H+pulse] = B

vo[:,counter1[2]] = A["V"][:,12]
vo[:,counter2[2]] = A["V"][:,21]

# Signed analogue delay line.
a = 1.0/32768.0
wi[2*H+delays[0],2] = a
for prior,current in zip(delays[:-1],delays[1:]):
    wh[2*H+current,prior] = 1.0
vo[:,delays[7]] = A["V"][:,18]/a

# Source gated positive/negative readout combined into one signed state.
bi[gated_read] = -G*0.5
for old in auto:
    wh[gated_read,mapping[old]] = G*A["W"][39,old]
wh[2*H+gated_read,delays[7]] = 1.0
vo[:,gated_read] = A["V"][:,39]/a

# Direct signed sample-and-hold registers.
for holder,trigger,lag,out_source in [
    (holds[0],initial_pulse,0,32),
    (holds[1],counter1[2],6,15),
    (holds[2],counter2[2],1,8),
]:
    bi[H+holder] = G*0.5
    wh[H+holder,trigger] = -G
    wh[2*H+holder,delays[lag]] = 1.0
    vo[:,holder] = A["V"][:,out_source]/a

assert all(v.dtype == np.float64 and np.all(np.isfinite(v)) for v in P.values())
assert max(np.max(np.abs(v)) for v in P.values()) <= 2**20
np.savez("/work/answer.npz", **P)
metadata = {
    "auto_source_indices": auto, "constant":constant, "initial_pulse":initial_pulse,
    "counter1":counter1, "counter2":counter2, "counter_decode":decode.tolist(),
    "delays":delays, "gated_read":gated_read, "holds":holds, "analogue_scale":a,
    "active_units":36, "unused_units":15
}
with open("/work/design.json","w") as f:
    json.dump(metadata,f,indent=2)
for period in [139,69]:
    bound = 256*(8/15)*s**4*period**5
    print("256-step counter-error bound, period",period,":",bound,
          "; pulse-logit margin >=",pulse_gain*(0.5-bound))
print("Analogue output-error bounds:", a*a/3*np.array([0,34,12,32.5]))
print("Largest weight:",max(np.max(np.abs(v)) for v in P.values()))

# Generate evaluation inputs only; evaluation will be through EXECUTE.
rng = np.random.default_rng(186731)
X = np.empty((16,256,3),dtype=np.float64)
X[:,:,:2] = 2*rng.integers(0,2,size=(16,256,2))-1
X[:,:,2] = (2*rng.integers(0,128,size=(16,256))-127)/128
np.save("/work/random_first8.npy",X[:8])
np.save("/work/random_last8.npy",X[8:])
