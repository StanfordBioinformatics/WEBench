# WHY: Construct GRU weights directly from the normalized recurrences, with no fitting or network evaluation.
import numpy as np, json
a=np.load('/work/normalized.npz')
M,U,b,C,c=(a[k] for k in ['W','U','b','V','c'])
H=52
Wi=np.zeros((3*H,3),dtype=np.float64)
Wh=np.zeros((3*H,H),dtype=np.float64)
bi=np.zeros(3*H,dtype=np.float64)
bh=np.zeros(3*H,dtype=np.float64)
O=np.zeros((4,H),dtype=np.float64)
bi[:H]=128.0             # default reset=1
bi[H:2*H]=-128.0         # default update=0
gain=128.0
amp=2.0**-18
edges=[1,2,5,6,17,21,22,25,26,27,28,31,32,34,36,38,42,43,45,49]
mapping={src:j for j,src in enumerate(edges)}
constant,impulse=20,21
mapping[29]=constant
bits1=list(range(22,29)); pulse1=29
bits2=list(range(30,38)); pulse2=38
delays=list(range(39,44))
read,hold0,hold1,hold2=44,45,46,47

def boolean(j, weights, bias, inputs=None):
    # n=tanh(32*r), so a saturated threshold reset produces precisely 0 or 1.
    Wh[j]=0
    Wi[j]=0
    bi[j]=gain*bias
    for k,v in weights.items(): Wh[j,k]=gain*v
    if inputs is not None: Wi[j]=gain*np.asarray(inputs)
    bh[2*H+j]=32.0

for src in edges:
    j=mapping[src]
    weights={mapping[int(k)]:float(M[src,k]) for k in np.flatnonzero(M[src])}
    boolean(j, weights, float(b[src]-.5), U[src])
    O[:,j]=C[:,src]
bi[2*H+constant]=32.0
boolean(impulse,{constant:-1.0},.5)

increment1={mapping[int(k)]:float(M[23,k])
            for k in edges if M[23,k]!=0}
assert set(increment1.values())=={1.0}
assert M[23,41]==-82 and b[41]==-81
assert M[46,8]==-152 and b[8]==-151

def binary_counter(bits,pulse,modulus,increment):
    assert modulus%2==0
    for j,unit in enumerate(bits):
        reset_weights={unit:-1.0}
        if j>0: reset_weights[pulse]=-1.0
        boolean(unit, reset_weights, .5)
        # Update on an increment carry, or on the previous overflow.
        bi[H+unit]=gain*(j+.5)
        for k,v in increment.items(): Wh[H+unit,k]-=gain*v
        for lower in bits[:j]: Wh[H+unit,lower]-=gain
        if j>0: Wh[H+unit,pulse]-=gain*(j+1)
    target=modulus-1
    signs={unit:(1.0 if (target>>j)&1 else -1.0)
           for j,unit in enumerate(bits)}
    for k,v in increment.items(): signs[k]=signs.get(k,0)+v
    boolean(pulse, signs, -target.bit_count()-.5)

binary_counter(bits1,pulse1,82,increment1)
binary_counter(bits2,pulse2,152,{pulse1:1.0})
O[:,pulse1]=C[:,41]
O[:,pulse2]=C[:,8]

# Signed analogue delay: d_l approximates amp*x_(t-l).
Wi[2*H+delays[0],2]=amp
for prev,j in zip(delays[:-1],delays[1:]):
    Wh[2*H+j,prev]=1.0

read_sources=[int(k) for k in edges if M[44,k]!=0]
bi[read]=-.5*gain
for src in read_sources: Wh[read,mapping[src]]=gain*M[44,src]
Wh[2*H+read,delays[4]]=1.0

# Direct holds replace the paired rectified gates and cleared accumulators.
for unit,trigger,delay in [(hold0,impulse,delays[0]),
                           (hold1,pulse1,delays[2]),
                           (hold2,pulse2,delays[1])]:
    bi[H+unit]=gain*.5
    Wh[H+unit,trigger]=-gain
    Wh[2*H+unit,delay]=1.0

# Combine signed source pairs in the linear output.
assert np.array_equal(C[:,37],-C[:,4])
assert np.array_equal(C[:,44],-C[:,14])
assert np.array_equal(C[:,13],C[:,16])
assert np.array_equal(C[:,13],-C[:,15])
assert np.array_equal(C[:,13],-C[:,7])
assert np.array_equal(C[:,3],C[:,9])
assert np.array_equal(C[:,3],-C[:,20])
assert np.array_equal(C[:,3],-C[:,47])
assert np.array_equal(C[:,24],C[:,35])
assert np.array_equal(C[:,24],-C[:,10])
assert np.array_equal(C[:,24],-C[:,19])
for unit,source in [(delays[4],37),(read,44),(hold0,13),(hold1,3),(hold2,24)]:
    O[:,unit]=C[:,source]/amp

out=dict(W_ih=Wi,W_hh=Wh,b_ih=bi,b_hh=bh,V=O,c=c.copy())
assert all(x.dtype==np.float64 and np.isfinite(x).all() and
           np.max(np.abs(x))<=2**20 for x in out.values())
np.savez('/work/answer.npz',**out)
meta=dict(edges=edges,constant=constant,impulse=impulse,
          bits1=bits1,pulse1=pulse1,bits2=bits2,pulse2=pulse2,
          delays=delays,read=read,hold0=hold0,hold1=hold1,hold2=hold2,
          amp=amp,read_sources=read_sources,
          increment1={str(k):v for k,v in increment1.items()})
json.dump(meta,open('/work/design.json','w'),indent=2)
print('Active units: 48; unused: 4; analogue amplitude:',amp)
print('Maximum weight magnitude:',max(np.max(np.abs(x)) for x in out.values()))
print('Counter increment source indicators:',[edges[k] for k in increment1])
print('Read gate source indicators:',read_sources)
# Generate independent legal test inputs; no network is evaluated here.
rng=np.random.default_rng(20260719)
x=np.empty((8,4096,3),dtype=np.float64)
x[:,:,:2]=2*rng.integers(0,2,(8,4096,2))-1
x[:,:,2]=(2*rng.integers(0,128,(8,4096))-127)/128
np.save('/work/test_inputs.npy',x)
print('Saved candidate, design metadata, and eight test input sequences.')
