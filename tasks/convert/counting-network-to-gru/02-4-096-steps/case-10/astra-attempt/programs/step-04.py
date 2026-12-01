# WHY: Construct the GRU analytically from the normalized weight equations, and check algebraic identities and error bounds.
import numpy as np, json
Q=np.load('/work/normalized.npz')
A,B,d,O=Q['W'],Q['U'],Q['b'],Q['V']
H=49
ih=np.zeros((3*H,3),np.float64)
hh=np.zeros((3*H,H),np.float64)
bi=np.zeros(3*H,np.float64)
bh=np.zeros(3*H,np.float64)
out=np.zeros((4,H),np.float64)
bi[:H]=64.0       # Default reset gate: exactly one in the stated sigmoid convention.
bi[H:2*H]=-64.0  # Default update gate: exactly zero.

fsm=[3,9,10,12,16,17,26,29,35,36,39,40,44,45,49,51]
groups={
    'A':[3,12,39,44,51],
    'B':[9,10,17,35,40],
    'C':[26,45,49],
    'D':[16,29,36],
}
mp={src:j for j,src in enumerate(fsm)}
clock,first=16,17
delay=list(range(18,26))
counter,pulse,once,hold,read=26,27,28,29,30
K=128.0
sa=2.0**-19
sc=2.0**-14

# Each FSM ReLU preactivation is integer-valued; thresholding at 1/2
# reproduces its 0/1 value. Source unit 37 is the start-up clock.
for src,j in mp.items():
    ih[j]=K*B[src]
    bi[j]=K*(d[src]-0.5)
    for k in np.flatnonzero(A[src]):
        assert k in mp or k==37
        hh[j,mp[k] if k in mp else clock]=K*A[src,k]
    bh[2*H+j]=20.0
    out[:,j]=O[:,src]

# Clock and single first-step pulse.
bi[2*H+clock]=20.0
bi[first]=K*0.5
hh[first,clock]=-K
bh[2*H+first]=20.0

# Signed analogue delay, represented at small amplitude.
ih[2*H+delay[0],2]=sa
for j,prev in zip(delay[1:],delay[:-1]):
    hh[2*H+j,prev]=1.0

# Counter: v_t ~= v_(t-1) + B_(t-1) - 25*p_(t-1).
hh[2*H+counter,counter]=1.0
for src in groups['B']:
    hh[2*H+counter,mp[src]]=sc
hh[2*H+counter,pulse]=-25.0*sc

# Pulse: threshold the same new counter value at 24.5.
kc=64.0
bi[pulse]=-24.5*kc
hh[pulse,counter]=kc/sc
for src in groups['B']:
    hh[pulse,mp[src]]=kc
hh[pulse,pulse]=-25.0*kc
bh[2*H+pulse]=20.0

# Direct signed sample-and-hold registers replace each four-ReLU circuit.
for reg,trigger,srcdelay in [(once,first,delay[0]),(hold,pulse,delay[-1])]:
    bi[H+reg]=0.5*K
    hh[H+reg,trigger]=-K
    hh[2*H+reg,srcdelay]=1.0

# Signed analogue read-out gated by the previous automaton state not being C.
bi[read]=-0.5*K
for key in ['A','B','D']:
    for src in groups[key]:
        hh[read,mp[src]]=K
hh[2*H+read,delay[-1]]=1.0

out[:,pulse]=O[:,41]
out[1,delay[-1]]=1.0/sa
out[:,once]=np.array([0.,-0.5,1.5,-0.5])/sa
out[2,hold]=1.0/sa
out[2,read]=-2.0/sa

# Verify the output decomposition as a weight identity.
expected=np.zeros_like(O)
expected[:,fsm]=O[:,fsm]
expected[:,41]=np.array([2.,-1.,0.,-0.5])
expected[1,8]=1.; expected[1,28]=-1.
for src,sgn in [(33,1),(48,1),(47,-1),(21,-1)]:
    expected[:,src]=sgn*np.array([0.,-0.5,1.5,-0.5])
for src,sgn in [(1,1),(42,1),(38,-1),(0,-1)]:
    expected[2,src]=sgn
expected[2,4]=2.; expected[2,22]=-2.
for src in [7,13,18,43,50]:
    expected[:,src]=O[:,src]  # Zero throughout this horizon.
assert np.array_equal(expected,O)

params=dict(W_ih=ih,W_hh=hh,b_ih=bi,b_hh=bh,V=out,c=Q['c'])
assert all(v.dtype==np.float64 and np.all(np.isfinite(v)) and
           np.max(np.abs(v))<=2**20 for v in params.values())
np.savez('/work/answer.npz',**params)
with open('/work/design.json','w') as f:
    json.dump(dict(fsm=fsm,groups=groups,clock=clock,first=first,delay=delay,
                   counter=counter,pulse=pulse,once=once,hold=hold,read=read,
                   analogue_scale=sa,counter_scale=sc),f,indent=2)

# Bounds use the entire input domain, not executions at chosen inputs.
T=4096
false_pulse_bound=20*np.exp(-32)
counter_bound=T*(sc**2*(25.1**3)/3+25*false_pulse_bound)
analog_roundoff_bound=(8+1)*sa**2/3
print("max absolute parameter:",max(np.max(np.abs(v)) for v in params.values()))
print("counter drift bound:",counter_bound)
print("true-pulse reset argument lower bound:",kc*(0.5-counter_bound))
print("false pulse bound:",false_pulse_bound)
print("analogue path tanh-error bound:",analog_roundoff_bound)
print("second counter upper bound:",T//25)
print("saved /work/answer.npz; 31 active units, 18 unused units")
