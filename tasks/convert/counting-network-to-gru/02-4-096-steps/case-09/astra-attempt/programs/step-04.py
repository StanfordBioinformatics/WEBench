# WHY: Construct GRU weights from the recovered equations, with no behavioral fitting.
import numpy as np, json
q=np.load('/work/canonical.npz')
H=46
Wi=np.zeros((3*H,3),dtype=np.float64)
Wh=np.zeros((3*H,H),dtype=np.float64)
bi=np.zeros(3*H,dtype=np.float64)
bh=np.zeros(3*H,dtype=np.float64)
V=np.zeros((4,H),dtype=np.float64)
c=q['c'].copy()
bi[:H]=100.0                 # default reset gate = 1
bi[H:2*H]=-100.0             # default update gate = 0

auto=[5,16,17,19,23,24,29,32,33,36,37,42]
mapping={old:new for new,old in enumerate(auto)}
clock,start=12,13
delay=list(range(14,22))
count,pulse,hold_once,hold_A,gated=22,23,24,25,26
mapping[46]=clock
event=[mapping[i] for i in [17,32,33,37,42]]
read_enable=[mapping[i] for i in [5,17,23,24,29,32,33,37,42]]
eps=2.0**-17
delta=1.e-4
gain=100.0

# Each Boolean transition is relu(a) on reachable integral a<=1:
# reset = 1[a>1/2], candidate = tanh(20*reset), update = 0.
for old in auto:
    i=mapping[old]
    Wi[i]=gain*q['U'][old]
    bi[i]=gain*(q['b'][old]-.5)
    for j in np.flatnonzero(q['W'][old]):
        assert int(j) in mapping
        Wh[i,mapping[int(j)]]=gain*q['W'][old,j]
    bh[2*H+i]=20.
    V[:,i]=q['V'][:,old]

# Constant-one state and the first-step pulse.
bi[2*H+clock]=20.
bi[start]=50.
Wh[start,clock]=-100.
bh[2*H+start]=20.

# Signed delay line; tanh is used in its small-amplitude linear regime.
Wi[2*H+delay[0],2]=eps
for prev,i in zip(delay[:-1],delay[1:]):
    Wh[2*H+i,prev]=1.

# Modulo-49 count. Hold on no event; increment otherwise, wrapping 48 to 0.
threshold=47.5*delta
bi[count]=1.e6*threshold
Wh[count,count]=-1.e6
bi[H+count]=50.
Wh[H+count,event]=-100.
Wh[2*H+count,count]=1.
bh[2*H+count]=delta

# Pulse on precisely the event that wraps the modulo counter.
bi[pulse]=-(1.e6*threshold+100.)
Wh[pulse,count]=1.e6
Wh[pulse,event]=100.
bh[2*H+pulse]=20.

# Overwriting sample-and-hold registers, otherwise held exactly by z=1.
for i,trigger,source in [
    (hold_once,start,delay[0]),
    (hold_A,pulse,delay[2]),
]:
    bi[H+i]=50.
    Wh[H+i,trigger]=-100.
    Wh[2*H+i,source]=1.

# Gated readout of the previous eight-step delay.
bi[gated]=-50.
Wh[gated,read_enable]=100.
Wh[2*H+gated,delay[-1]]=1.

# Exact algebraic readout after combining positive/negative ReLU pairs.
V[0,delay[-1]]=-1./eps
V[1,hold_A]=.5/eps
V[1,pulse]=1.
V[2,hold_once]=-1./eps
V[2,gated]=.5/eps
V[3,hold_once]=2./eps
V[3,gated]=1.5/eps

weights=dict(W_ih=Wi,W_hh=Wh,b_ih=bi,b_hh=bh,V=V,c=c)
for name,a in weights.items():
    assert a.dtype==np.float64 and np.all(np.isfinite(a))
    assert np.max(np.abs(a))<=2**20
np.savez('/work/answer.npz',**weights)
layout=dict(automaton=mapping,clock=clock,start=start,delay=delay,
            count=count,pulse=pulse,hold_once=hold_once,hold_A=hold_A,
            gated=gated,eps=eps,delta=delta)
with open('/work/layout.json','w') as f: json.dump(layout,f,indent=2)

# Analytical bounds, not trajectory calculations:
# u-tanh(u) <= u^3/3. At most 48 increments occur before an exact reset.
drift=delta**2*(48*49/2)**2/3
pulse_margin=1.e6*delta*(.5-drift)
# At most nine tanh applications per analogue value; held states do not drift.
analog_bound=9*eps**2/3
print('Active units:',27,'of',H)
print('Maximum weight:',max(np.max(np.abs(a)) for a in weights.values()))
print('Counter integer-coordinate drift bound:',drift)
print('Minimum intended counter gate margin:',pulse_margin)
print('Conservative analogue readout error bound:',4*analog_bound)
print('Saved /work/answer.npz')

# Prepare independent legal inputs for EXECUTE, without evaluating any network.
rng=np.random.default_rng(812764)
x=np.empty((16,4096,3),dtype=np.float64)
x[:,:,:2]=2*rng.integers(0,2,size=(16,4096,2))-1
x[:,:,2]=(2*rng.integers(0,128,size=(16,4096))-127)/128.
np.save('/work/random_a.npy',x[:8])
np.save('/work/random_b.npy',x[8:])
stress=np.empty((8,4096,3),dtype=np.float64)
for i,(a,b) in enumerate([(-1,1),(1,1),(1,-1),(-1,-1)]*2):
    stress[i,:,0]=a
    stress[i,:,1]=b
    stress[i,:,2]=1. if i<4 else -1.
# Include changing signs and analogue values in the last two stress cases.
stress[6,:,:2]=2*rng.integers(0,2,size=(4096,2))-1
stress[6,:,2]=np.where(np.arange(4096)%2,1.,-1.)
stress[7,:,:2]=np.tile(np.array([[-1,1],[-1,1],[1,-1],[1,1]],float),(1024,1))
stress[7,:,2]=np.linspace(-1.,1.,4096)
np.save('/work/stress.npy',stress)
