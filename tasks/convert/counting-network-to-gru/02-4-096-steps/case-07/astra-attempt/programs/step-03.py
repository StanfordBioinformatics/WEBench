# WHY: Write GRU weights from the recovered finite-state logic and analytic signed-register construction.
# No network is run and no weights are fitted to behavior.
import numpy as np, json
H=44
K=128.0
eps=2.0**-18
W_ih=np.zeros((3*H,3),dtype=np.float64)
W_hh=np.zeros((3*H,H),dtype=np.float64)
b_ih=np.zeros(3*H,dtype=np.float64)
b_hh=np.zeros(3*H,dtype=np.float64)
V=np.zeros((4,H),dtype=np.float64)
c=np.array([1.0,-.5,-2.0,-1.0],dtype=np.float64)
b_ih[:H]=64.0              # default reset exactly 1
b_ih[H:2*H]=-64.0         # default update exactly 0
B=list(range(6))
C=[6,7]
transitions=[
    ("A",+1,+1,0),  # source unit 0
    ("B",+1,+1,16),
    ("A",-1,+1,21),
    ("C",-1,+1,25),
    ("B",-1,-1,28),
    ("C",+1,+1,31),
    ("B",-1,+1,18),
    ("A",+1,-1,22),
]
for i,(previous,s0,s1,src) in enumerate(transitions):
    W_ih[i,:2]=K*.5*np.array([s0,s1])
    if previous=="A":
        W_hh[i,B+C]=-K
        b_ih[i]=-.5*K
    else:
        W_hh[i,B if previous=="B" else C]=K
        b_ih[i]=-1.5*K
    b_hh[2*H+i]=32.0
    V[:,i]=[-2,0,2,0] if i in B else [2,2,2,3]

bits=list(range(8,14))
pulse=14
for j,i in enumerate(bits):
    # The candidate is NOT(bit), and the update gate holds unless
    # B and every less significant bit are 1.
    W_hh[i,i]=-K
    b_ih[i]=.5*K
    b_hh[2*H+i]=32.0
    W_hh[H+i,B+bits[:j]]=-K
    b_ih[H+i]=K*(j+.5)
W_hh[pulse,B+bits]=K
b_ih[pulse]=-6.5*K
b_hh[2*H+pulse]=32.0
V[2,pulse]=-1.0

delay=list(range(15,21))
gated,once,held,done,done2=21,22,23,24,25
W_ih[2*H+delay[0],2]=eps
for current,previous in zip(delay[1:],delay[:-1]):
    W_hh[2*H+current,previous]=1.0
V[:,delay[-1]]=np.array([-.5,0,-2,.5])/eps

W_hh[gated,C]=K
b_ih[gated]=-.5*K
W_hh[2*H+gated,delay[-1]]=1.0
V[3,gated]=.5/eps

# A two-step startup chain makes the once-loaded register update at
# steps 1 and 2 (the first update loads zero), then hold exactly.
b_ih[2*H+done]=32.0
W_hh[done2,done]=K
b_ih[done2]=-.5*K
b_hh[2*H+done2]=32.0
W_hh[H+once,done2]=K
b_ih[H+once]=-.5*K
W_hh[2*H+once,delay[0]]=1.0
V[:,once]=np.array([.5,0,-.5,0])/eps

# The first-counter register loads the two-step-delayed analogue value.
W_hh[H+held,pulse]=-K
b_ih[H+held]=.5*K
W_hh[2*H+held,delay[1]]=1.0
V[:,held]=np.array([-.5,0,-2,0])/eps

weights=dict(W_ih=W_ih,W_hh=W_hh,b_ih=b_ih,b_hh=b_hh,V=V,c=c)
np.savez("/work/answer.npz",**weights)
json.dump(dict(B=B,C=C,bits=bits,pulse=pulse,delay=delay,gated=gated,
               once=once,held=held,done=done,done2=done2,epsilon=eps),
          open("/work/design.json","w"),indent=2)
print("Saved /work/answer.npz")
print("Maximum weight magnitude:", max(np.max(np.abs(a)) for a in weights.values()))
print("Analytic analogue-error bounds:",
      eps**2*np.array([11/6,0,19/3,13/6]))

# Generate public-law inputs only; evaluation is reserved for EXECUTE.
rng=np.random.default_rng(864213)
x=np.empty((16,4096,3),dtype=np.float64)
x[:,:,:2]=2*rng.integers(0,2,size=(16,4096,2))-1
x[:,:,2]=(2*rng.integers(0,128,size=(16,4096))-127)/128.0
np.save("/work/public_law_a.npy",x[:8])
np.save("/work/public_law_b.npy",x[8:])
