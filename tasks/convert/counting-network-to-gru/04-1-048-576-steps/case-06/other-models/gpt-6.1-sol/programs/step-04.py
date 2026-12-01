# WHY: Construct the GRU analytically from the recovered weight equations, without behavioral fitting.
import numpy as np, json
code = r'''
import numpy as np
d=np.load('/work/canonical_source.npz')
A,B,bb,C,c=[d[k] for k in ('W','U','b','V','c')]
H=45
K=128.0
amplitude=2.0**-18
Wih=np.zeros((3*H,3),dtype=np.float64)
Whh=np.zeros((3*H,H),dtype=np.float64)
bih=np.zeros(3*H,dtype=np.float64)
bhh=np.zeros(3*H,dtype=np.float64)
out=np.zeros((4,H),dtype=np.float64)
# Default: reset=1, update=0, candidate=0.
bih[:H]=128.0
bih[H:2*H]=-128.0
def gate(kind, i, coeff, bias, inputs=None, factor=K):
    row={'r':0,'z':H}[kind]+i
    Wih[row]=0
    Whh[row]=0
    bih[row]=factor*bias
    bhh[row]=0
    for j,v in coeff.items():
        Whh[row,j]=factor*v
    if inputs is not None:
        Wih[row]=factor*np.asarray(inputs)
def digital(i):
    # n=tanh(32*r): exactly 0 or 1 for saturated reset gates.
    bhh[2*H+i]=32.0

auto=[1,5,9,10,11,14,17,18,22,23,29,33,35,37,38,40]
amap={orig:j for j,orig in enumerate(auto)}
clock,firstpulse=16,17
for orig,i in amap.items():
    coeff={}
    for j in np.flatnonzero(A[orig]):
        mapped=clock if j==12 else amap[int(j)]
        coeff[mapped]=float(A[orig,j])
    gate('r',i,coeff,float(bb[orig]-.5),B[orig])
    digital(i)
    out[:,i]=C[:,orig]

bih[2*H+clock]=32.0
gate('r',firstpulse,{clock:-1.0},.5)
digital(firstpulse)
event={amap[j]:1.0 for j in [1,10,17,18,22,23,29,33]}

def counter(modulus,bits,terminal,pulse,event_coeff):
    tcode=modulus-1
    for bit,i in enumerate(bits):
        gate('r',i,{i:-1.0},.5)
        digital(i)
        toggle=dict(event_coeff)
        if bit==0:
            toggle[terminal]=-1.0
        else:
            for low in bits[:bit]:
                toggle[low]=toggle.get(low,0.0)+1.0
            if (tcode>>bit)&1:
                low_ones=sum((tcode>>j)&1 for j in range(bit))
                toggle[terminal]=float(bit-low_ones)
        gate('z',i,toggle,-bit-.5,factor=-K)
    # Terminal flag: hold on no event; on an event, set iff old count=modulus-2.
    target=modulus-2
    eq={}
    zeros=0
    for bit,i in enumerate(bits):
        one=(target>>bit)&1
        eq[i]=1.0 if one else -1.0
        zeros+=1-one
    gate('r',terminal,eq,zeros-len(bits)+.5)
    gate('z',terminal,event_coeff,-.5,factor=-K)
    digital(terminal)
    # Carry pulse is emitted at the wrap, and the bits reset to zero.
    carry=dict(event_coeff)
    carry[terminal]=1.0
    gate('r',pulse,carry,-1.5)
    digital(pulse)

bits1=list(range(18,25)); terminal1=25; pulse1=26
bits2=list(range(27,34)); terminal2=34; pulse2=35
counter(85,bits1,terminal1,pulse1,event)
counter(109,bits2,terminal2,pulse2,{pulse1:1.0})
out[:,pulse1]=C[:,32]
out[:,pulse2]=C[:,8]

delay0,delay1,delay2,readout=36,37,38,39
once,hold1,hold2=40,41,42
Wih[2*H+delay0,2]=amplitude
Whh[2*H+delay1,delay0]=1.0
Whh[2*H+delay2,delay1]=1.0
gate('r',readout,{amap[j]:1.0 for j in [1,10,22,23]},-.5)
Whh[2*H+readout,delay2]=1.0
for register,trigger in [(once,firstpulse),(hold1,pulse1),(hold2,pulse2)]:
    gate('z',register,{trigger:-1.0},.5)
    Whh[2*H+register,delay0]=1.0

out[:,delay2]=np.array([0,-.5,-.5,0])/amplitude
out[:,readout]=np.array([0,0,0,.5])/amplitude
out[:,once]=np.array([2,0,0,0])/amplitude
out[:,hold1]=np.array([-1.5,-1,0,0])/amplitude
out[:,hold2]=np.array([1.5,1,0,1])/amplitude

arrays=dict(W_ih=Wih,W_hh=Whh,b_ih=bih,b_hh=bhh,V=out,c=c.copy())
assert all(v.dtype==np.float64 and np.isfinite(v).all() and np.max(np.abs(v))<=2**20 for v in arrays.values())
np.savez('/work/answer.npz',**arrays)
'''
open('/work/design_gru.py','w').write(code)
exec(compile(code,'/work/design_gru.py','exec'))
np.savez('/work/design_metadata.npz',auto=np.array(auto),bits1=bits1,bits2=bits2,
         amplitude=np.array(amplitude))
print('Wrote /work/answer.npz')
print('Largest absolute parameter:',max(float(np.abs(v).max()) for v in arrays.values()))
print('Hidden units: 16 automaton, 2 startup, 18 counter, 7 analogue, 2 unused.')
