# WHY: Write GRU weights from the recovered equations, without fitting or running a network.
import numpy as np, json
a=np.load('/work/normalized.npz')
H=46
K=128.0
alpha=2.0**-18
I=np.zeros((3*H,3),dtype=np.float64)
R=np.zeros((3*H,H),dtype=np.float64)
bi=np.zeros(3*H,dtype=np.float64)
bh=np.zeros(3*H,dtype=np.float64)
V=np.zeros((4,H),dtype=np.float64)
# Default: fully open reset gate, fully overwrite update gate, zero candidate.
bi[:H]=64.0
bi[H:2*H]=-64.0

auto=[5,16,33,36,17,19,37,23,24,32,42,29]
mp={src:dst for dst,src in enumerate(auto)}
C,P=12,13
mp[46]=C
bits1=list(range(14,20)); pulse1=20
bits2=list(range(21,29)); pulse2=29
delay=list(range(30,38))
read,once,fast,slow=38,39,40,41

def boolean(j, coeff=None, bias=0.0, inp=None):
    # Boolean value = 1 iff the affine expression is positive.
    # All used expressions have margin >= 1/2.
    I[j]=0
    R[j]=0
    bi[j]=K*bias
    if coeff:
        for idx,val in coeff.items():
            R[j,idx]=K*val
    if inp is not None:
        I[j]=K*np.asarray(inp)
    bh[2*H+j]=32.0

for src in auto:
    coeff={}
    for idx,val in enumerate(a['W'][src]):
        if val:
            assert idx in mp
            coeff[mp[idx]]=float(val)
    boolean(mp[src],coeff,float(a['b'][src]-.5),a['U'][src])
    V[:,mp[src]]=a['V'][:,src]

# A permanent initialization flag and a one-step pulse.
bi[2*H+C]=32.0
boolean(P,{C:-1},.5)

enable1={mp[j]:1.0 for j in [17,32,33,37,42]}
enable2={pulse1:1.0}

def binary_counter(bits,pulse,modulus,enable):
    # Encode q in {0,...,modulus}, with pulse = [q=modulus].
    # q_new = q + enable - modulus*pulse.
    for i,j in enumerate(bits):
        # Overwrite iff enable & all lower bits, or reset pulse.
        bi[H+j]=K*(i+.5)
        for idx,val in enable.items():
            R[H+j,idx]-=K*val
        for lower in bits[:i]:
            R[H+j,lower]-=K
        R[H+j,pulse]-=K*(i+1)
        if i==0:
            # On reset, the least significant bit becomes enable.
            coeff=dict(enable)
            coeff[j]=coeff.get(j,0)-1.0
            coeff[pulse]=coeff.get(pulse,0)+float(modulus&1)
            boolean(j,coeff,-.5)
        else:
            # Normal overwrite flips this bit; reset clears it.
            boolean(j,{j:-1.0,pulse:-1.0},.5)

binary_counter(bits1,pulse1,49,enable1)
# Wrap 49 iff old q=48 and enable=1; inhibit the old q=49 reset state.
coeff=dict(enable1)
coeff[bits1[4]]=1.0
coeff[bits1[5]]=1.0
coeff[pulse1]=-1.0
boolean(pulse1,coeff,-2.5)

binary_counter(bits2,pulse2,136,enable2)
# Within 0..136, high bit and three low bits all 1 identify q=135.
coeff=dict(enable2)
for bit in [bits2[7],bits2[2],bits2[1],bits2[0]]:
    coeff[bit]=1.0
boolean(pulse2,coeff,-4.5)

# Signed analogue delay, scaled to keep tanh in its linear regime.
I[2*H+delay[0],2]=alpha
for j,prev in zip(delay[1:],delay[:-1]):
    R[2*H+j,prev]=1.0

# Gated read of the previous final delay element.
gated_sources=[5,17,23,24,29,32,33,37,42]
bi[read]=-.5*K
R[read]=0
for src in gated_sources:
    R[read,mp[src]]=K
R[2*H+read,delay[7]]=1.0

# Sample-and-hold: exact z=1 between loading events.
for dst,trigger,tap in [(once,P,0),(fast,pulse1,2),(slow,pulse2,6)]:
    bi[H+dst]=.5*K
    R[H+dst,trigger]=-K
    R[2*H+dst,delay[tap]]=1.0

V[:,pulse1]=[0,1,0,0]
V[:,pulse2]=[0,-1,0,-1]
V[:,delay[7]]=np.array([-1,0,0,0])/alpha
V[:,read]=np.array([0,0,.5,1.5])/alpha
V[:,once]=np.array([0,0,-1,2])/alpha
V[:,fast]=np.array([0,.5,0,0])/alpha
V[:,slow]=np.array([1.5,.5,-2,0])/alpha

out=dict(W_ih=I,W_hh=R,b_ih=bi,b_hh=bh,V=V,c=a['c'].copy())
for name,v in out.items():
    assert v.dtype==np.float64 and np.isfinite(v).all()
    assert abs(v).max()<=2**20
np.savez('/work/answer.npz',**out)
json.dump(dict(auto=mp,C=C,P=P,bits1=bits1,pulse1=pulse1,
               bits2=bits2,pulse2=pulse2,delay=delay,read=read,
               once=once,fast=fast,slow=slow,alpha=alpha),
          open('/work/design.json','w'),indent=2)

# Generate test inputs only; do not evaluate either network.
rng=np.random.default_rng(20260519)
x=np.empty((8,4096,3),dtype=np.float64)
x[:,:,:2]=2*rng.integers(0,2,size=(8,4096,2))-1
x[:,:,2]=(2*rng.integers(0,128,size=(8,4096))-127)/128
np.save('/work/public_law_inputs.npy',x)
print('Wrote answer.npz; active units 42; alpha',alpha)
print('Tensor magnitude maxima:',{k:float(abs(v).max()) for k,v in out.items()})
print('Analytic per-output tanh-error bounds:',
      (alpha**2/3)*np.array([8+1.5*8,.5*4+.5*8,.5*9+2+2*8,1.5*9+2*2]))
