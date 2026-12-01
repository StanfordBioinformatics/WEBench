# WHY: Write GRU weights from the decoded mechanism, without fitting or executing a network.
import numpy as np, json
a=np.load("/work/normalized.npz")
A,B,d,O,c,auto=(a[k] for k in ("A","B","d","O","c","auto"))
H=52; K=128.; C=64.; alpha=2.**-17
Wi=np.zeros((3*H,3),dtype=np.float64)
Wh=np.zeros((3*H,H),dtype=np.float64)
bi=np.zeros(3*H,dtype=np.float64)
bh=np.zeros(3*H,dtype=np.float64)
Vo=np.zeros((4,H),dtype=np.float64)
bi[:H]=128.                         # default r = 1
bi[H:2*H]=-128.                     # default z = 0
amap={int(old):new for new,old in enumerate(auto)}
const,initial_pulse=20,21
bits1=list(range(22,29)); pulse1=29
bits2=list(range(30,38)); pulse2=38
delay=list(range(39,44)); gated=44
hold0,hold1,hold2=45,46,47
smap={**amap,29:const}

def indicator(j, coeff, bias, inp=None):
    """r is a saturated threshold; tanh(64*r) gives a 0/1 state."""
    Wh[j,:]=0.
    for k,v in coeff.items(): Wh[j,k]=K*v
    bi[j]=K*bias
    if inp is not None: Wi[j,:]=K*np.asarray(inp)
    bh[2*H+j]=C

# The source automaton has preactivations either 1 or <=0.
for old,j in amap.items():
    coeff={smap[int(k)]:float(A[old,k]) for k in np.flatnonzero(A[old])}
    indicator(j,coeff,float(d[old]-.5),B[old])
    Vo[:,j]=O[:,old]
bi[2*H+const]=C
indicator(initial_pulse,{const:-1.},.5)

event1={amap[int(k)]:float(A[23,k]) for k in auto if A[23,k]!=0}
event2={pulse1:1.}

def counter(bits,pulse,modulus,event):
    # A bit toggles on carry, or on the reset pulse if it is set in modulus.
    for k,j in enumerate(bits):
        bi[H+j]=K*(k+.5)
        for e,v in event.items(): Wh[H+j,e]-=K*v
        for lower in bits[:k]: Wh[H+j,lower]-=K
        if (modulus>>k)&1: Wh[H+j,pulse]-=K*(k+1)
        bi[2*H+j]=C
        Wh[2*H+j,j]=-C       # candidate = 1-old_bit, exactly at 0 and 1
    # The pulse is produced when the previous count is modulus-1 and event=1.
    target=modulus-1
    coeff=dict(event)
    for k,j in enumerate(bits): coeff[j]=1. if (target>>k)&1 else -1.
    indicator(pulse,coeff,-(target.bit_count()+.5))

counter(bits1,pulse1,82,event1)
counter(bits2,pulse2,152,event2)

# Signed analogue pipeline.
Wi[2*H+delay[0],2]=alpha
for previous,j in zip(delay[:-1],delay[1:]): Wh[2*H+j,previous]=1.

# Automaton-gated fifth delayed analogue sample.
gate_event={amap[int(k)]:float(A[44,k]) for k in auto if A[44,k]!=0}
for j,v in gate_event.items(): Wh[gated,j]=K*v
bi[gated]=-.5*K
Wh[2*H+gated,delay[4]]=1.

# Direct signed sample-and-hold registers.
for j,trigger,tap in [(hold0,initial_pulse,delay[0]),
                      (hold1,pulse1,delay[2]),
                      (hold2,pulse2,delay[1])]:
    bi[H+j]=.5*K
    Wh[H+j,trigger]=-K
    Wh[2*H+j,tap]=1.

# Algebraically merged source readout.
assert np.array_equal(O[:,3],O[:,9]) and np.array_equal(O[:,20],O[:,47])
assert np.array_equal(O[:,9],-O[:,47])
assert np.array_equal(O[:,13],O[:,16]) and np.array_equal(O[:,15],O[:,7])
assert np.array_equal(O[:,16],-O[:,7])
assert np.array_equal(O[:,24],O[:,35]) and np.array_equal(O[:,10],O[:,19])
assert np.array_equal(O[:,35],-O[:,19])
assert np.array_equal(O[:,37],-O[:,4])
assert np.array_equal(O[:,44],-O[:,14])
Vo[:,pulse1]=O[:,41]
Vo[:,pulse2]=O[:,8]
for j,old in [(delay[4],37),(gated,44),(hold0,16),(hold1,9),(hold2,35)]:
    Vo[:,j]=O[:,old]/alpha
out=dict(W_ih=Wi,W_hh=Wh,b_ih=bi,b_hh=bh,V=Vo,c=c.copy())
assert all(v.dtype==np.float64 and np.isfinite(v).all() and
           np.max(np.abs(v))<=2**20 for v in out.values())
np.savez("/work/answer.npz",**out)
manifest=dict(automaton=amap,constant=const,initial_pulse=initial_pulse,
              bits1=bits1,pulse1=pulse1,bits2=bits2,pulse2=pulse2,
              delay=delay,gated=gated,holds=[hold0,hold1,hold2],
              alpha=alpha)
open("/work/design.json","w").write(json.dumps(manifest,indent=2))
print("maximum weight",max(np.max(np.abs(v)) for v in out.values()))
print("analytical tanh truncation bounds by output:",
      alpha**2/3*np.array([11.,9.,17.5,2.]))
# Inputs only: sampling the public law, not executing either network.
rng=np.random.default_rng(20260317)
x=np.empty((8,4096,3),dtype=np.float64)
x[:,:,:2]=2*rng.integers(0,2,size=(8,4096,2))-1
x[:,:,2]=(2*rng.integers(0,128,size=(8,4096))-127)/128
np.save("/work/test_inputs.npy",x)
print("saved answer, design manifest, and eight 4096-step test sequences")
