# WHY: Construct the GRU directly from the decoded weight mechanism, and generate inputs for EXECUTE.
import numpy as np, json
a = np.load('/work/canonical.npz')
H, K, A = 41, 128.0, 32.0
scale = 2.0**-16
wi = np.zeros((3*H,3), dtype=np.float64)
wh = np.zeros((3*H,H), dtype=np.float64)
bi = np.zeros(3*H, dtype=np.float64)
bh = np.zeros(3*H, dtype=np.float64)
out = np.zeros((4,H), dtype=np.float64)
bi[:H] = K       # default reset = 1
bi[H:2*H] = -K   # default update = 0

auto_src = [5,7,8,9,14,21,25,29,30,31,32,37]
mapping = {j:i for i,j in enumerate(auto_src)}
constant, first = 12,13
mapping[18] = constant
bits24, pulse24 = list(range(14,19)),19
bits250, pulse250 = list(range(20,28)),28
delay = list(range(29,33))
read, once, hold24, hold250 = 33,34,35,36
Csrc = [8,14,30,31]
Cunits = [mapping[j] for j in Csrc]
ABsrc = [5,7,9,21,25,29,32,37]

# Boolean transition indicators: threshold each canonical ReLU preactivation at 1/2.
for src in auto_src:
    i = mapping[src]
    wi[i] = K*a['U'][src]
    bi[i] = K*(a['b'][src]-0.5)
    for j in np.flatnonzero(a['W'][src]):
        wh[i,mapping[int(j)]] = K*a['W'][src,j]
    bh[2*H+i] = A
    out[:,i] = a['V'][:,src]

# Initial-condition helpers.
bi[2*H+constant] = A
bi[first] = K*0.5
wh[first,constant] = -K
bh[2*H+first] = A

# Five binary bits for the first source counter (values 0 through 24).
# A pulse at 24 clears its two set high bits on the following step.
for bit,i in enumerate(bits24):
    bi[H+i] = K*(bit+0.5)
    wh[H+i,Cunits] = -K
    wh[H+i,bits24[:bit]] = -K
    if bit >= 3:
        wh[H+i,pulse24] = -K*(bit+1)
    bh[2*H+i] = A
    wh[2*H+i,i] = -A

bi[pulse24] = -K*23.5
wh[pulse24,bits24] = K*2.0**np.arange(5)
wh[pulse24,Cunits] = K
wh[pulse24,pulse24] = -K*24
bh[2*H+pulse24] = A
out[:,pulse24] = a['V'][:,28]

# Eight binary bits for the second source counter (values 0 through 250).
# Consecutive first-counter pulses are impossible, so its reset step has no increment.
for bit,i in enumerate(bits250):
    bi[H+i] = K*(bit+0.5)
    wh[H+i,pulse24] = -K
    wh[H+i,bits250[:bit]] = -K
    wh[H+i,pulse250] = -K*(bit+1)
    bi[i] = K*0.5
    wh[i,pulse250] = -K
    bh[2*H+i] = A
    wh[2*H+i,i] = -A

bi[pulse250] = -K*249.5
wh[pulse250,bits250] = K*2.0**np.arange(8)
wh[pulse250,pulse24] = K
wh[pulse250,pulse250] = -K*250
bh[2*H+pulse250] = A
out[:,pulse250] = a['V'][:,27]

# Signed analogue delay line; positive/negative source pairs are merged.
wi[2*H+delay[0],2] = scale
for prev,i in zip(delay[:-1],delay[1:]):
    wh[2*H+i,prev] = 1.0
out[:,delay[3]] = np.array([0,1,-1,0])/scale

# Read the fourth delay only when the preceding automaton state is A or B.
bi[read] = -K*0.5
wh[read,[mapping[j] for j in ABsrc]] = K
wh[2*H+read,delay[3]] = 1.0
out[:,read] = np.array([0.5,1,0,0])/scale

# Exact retention, with small-amplitude tanh copies only on load events.
for i,event,src,coeff in [
    (once,first,delay[0],[0,0,0,-1]),
    (hold24,pulse24,delay[2],[2,-2,0,0]),
    (hold250,pulse250,delay[3],[1,0,0,-2])
]:
    bi[H+i] = K*0.5
    wh[H+i,event] = -K
    wh[2*H+i,src] = 1.0
    out[:,i] = np.asarray(coeff)/scale

tensors = dict(W_ih=wi,W_hh=wh,b_ih=bi,b_hh=bh,V=out,c=a['c'].copy())
np.savez('/work/answer.npz', **tensors)
meta = dict(auto_src=auto_src, mapping=mapping, constant=constant, first=first,
            bits24=bits24,pulse24=pulse24,bits250=bits250,pulse250=pulse250,
            delay=delay,read=read,once=once,hold24=hold24,hold250=hold250,
            scale=scale)
with open('/work/design.json','w') as f:
    json.dump(meta,f)

print("Largest coefficient:", max(np.max(np.abs(v)) for v in tensors.values()))
print("Scalar saturation:", np.tanh(A), (1+np.tanh(64/2))/2, (1+np.tanh(-64/2))/2)
print("Analytic tanh-only error bounds:", np.array([15.5,17,4,12])*scale**2/3)

rng = np.random.default_rng(701923)
x = np.empty((8,4096,3), dtype=np.float64)
x[:,:,:2] = rng.choice([-1.0,1.0], size=(8,4096,2))
x[:,:,2] = (2*rng.integers(0,128,size=(8,4096))-127)/128
np.save('/work/public_law_inputs.npy', x)
print("Saved /work/answer.npz and eight public-law test sequences.")
