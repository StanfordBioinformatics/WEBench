# WHY: Construct the GRU analytically from normalized weights, with no behavior fitting.
import numpy as np, json
d=np.load("/work/normalized.npz")
meta=json.load(open("/work/structure.json"))
fsm=meta["fsm"]; groups=meta["groups"]
H=52; K=128.0; C=64.0; a=2.0**-18
P={
    "W_ih":np.zeros((3*H,3),dtype=np.float64),
    "W_hh":np.zeros((3*H,H),dtype=np.float64),
    "b_ih":np.zeros(3*H,dtype=np.float64),
    "b_hh":np.zeros(3*H,dtype=np.float64),
    "V":np.zeros((4,H),dtype=np.float64),
    "c":d["c"].copy()
}
wi,wh,bi,bh=P["W_ih"],P["W_hh"],P["b_ih"],P["b_hh"]
# Default gates: reset=1, update=0, candidate=0.
bi[:H]=64.0
bi[H:2*H]=-64.0
F={src:j for j,src in enumerate(fsm)}
started=20; firstpulse=21
bits1=list(range(22,29)); p1=29
bits2=list(range(30,38)); p2=38
delay=list(range(39,44)); gated=44
firstreg=45; reg1=46; reg2=47

# Automaton: normalized ReLU preactivation is either <=0 or exactly 1.
# Threshold at 1/2 and use the reset gate to select candidate 0 or 1.
for src,j in F.items():
    wi[j]=K*d["U"][src]
    bi[j]=K*(d["b"][src]-.5)
    for src2 in np.flatnonzero(d["W"][src]):
        dst=started if src2==29 else F[int(src2)]
        wh[j,dst]=K*d["W"][src,src2]
    bh[2*H+j]=C
    P["V"][:,j]=d["V"][:,src]
# Startup constant and first-step pulse.
bi[2*H+started]=C
bi[firstpulse]=K*.5
wh[firstpulse,started]=-K
bh[2*H+firstpulse]=C

def counter(bits,pulse,modulus,event):
    # Invariant: q in {0,...,modulus}, pulse = 1 iff q=modulus.
    # At the pulse, high bits set in modulus reset; bit zero receives event.
    for j,h in enumerate(bits):
        bi[H+h]=K*(j+.5)
        for k in bits[:j]: wh[H+h,k]=-K
        for k,v in event.items(): wh[H+h,k]-=K*v
        if (modulus>>j)&1:
            wh[H+h,pulse]-=K*(j+1)
        # Candidate is the exact Boolean complement, tanh(64*(1-h)).
        bi[2*H+h]=C
        wh[2*H+h,h]=-C
    # Pulse iff q + event - modulus*old_pulse >= modulus.
    bi[pulse]=-K*(modulus-.5)
    for j,h in enumerate(bits): wh[pulse,h]=K*(2**j)
    for k,v in event.items(): wh[pulse,k]+=K*v
    wh[pulse,pulse]-=K*modulus
    bh[2*H+pulse]=C

event1={F[src]:1.0 for src in groups["A"]+groups["D"]}
counter(bits1,p1,82,event1)
counter(bits2,p2,152,{p1:1.0})
P["V"][:,p1]=d["V"][:,41]
P["V"][:,p2]=d["V"][:,8]

# Signed analogue delay line.
wi[2*H+delay[0],2]=a
for j in range(1,5): wh[2*H+delay[j],delay[j-1]]=1.0
# Automaton-controlled signed delayed readout.
bi[gated]=-K*.5
for src in groups["C"]+groups["D"]: wh[gated,F[src]]=K
wh[2*H+gated,delay[4]]=1.0
# Three sample-and-holds: update exactly on the corresponding previous pulse.
for reg,trigger,source in [(firstreg,firstpulse,delay[0]),
                            (reg1,p1,delay[2]),(reg2,p2,delay[1])]:
    bi[H+reg]=K*.5
    wh[H+reg,trigger]=-K
    wh[2*H+reg,source]=1.0

# Compress paired positive/negative output terms.
for target,pos,neg in [(delay[4],37,4),(gated,44,14)]:
    assert np.array_equal(d["V"][:,pos],-d["V"][:,neg])
    P["V"][:,target]=d["V"][:,pos]/a
for target,pl,ph,nl,nh in [
    (firstreg,16,13,7,15),
    (reg1,9,3,47,20),
    (reg2,35,24,19,10)]:
    assert np.array_equal(d["V"][:,pl],d["V"][:,ph])
    assert np.array_equal(d["V"][:,pl],-d["V"][:,nl])
    assert np.array_equal(d["V"][:,pl],-d["V"][:,nh])
    P["V"][:,target]=d["V"][:,pl]/a

covered=set(fsm+[41,8,37,4,44,14,16,13,7,15,9,3,47,20,35,24,19,10])
assert all(not np.any(d["V"][:,i]) for i in range(50) if i not in covered)
assert all(np.all(np.isfinite(v)) and np.max(np.abs(v))<=2**20 for v in P.values())
np.savez("/work/answer.npz",**P)
layout=dict(F=F,started=started,firstpulse=firstpulse,bits1=bits1,p1=p1,
            bits2=bits2,p2=p2,delay=delay,gated=gated,
            firstreg=firstreg,reg1=reg1,reg2=reg2,scale=a)
json.dump(layout,open("/work/gru_layout.json","w"))
print("Active units: 48; zero unused units: 4")
print("Largest parameter magnitude:",max(np.max(np.abs(v)) for v in P.values()))
print("Real-arithmetic analogue error bounds per output:",
      (a*a/3)*np.array([11,9,17.5,2]))

# Inputs for EXECUTE only; no network is evaluated here.
rng=np.random.default_rng(20260917)
x=np.empty((8,4096,3),dtype=np.float64)
x[:,:,:2]=rng.choice([-1.0,1.0],size=(8,4096,2))
x[:,:,2]=(2*rng.integers(0,128,size=(8,4096))-127)/128
np.save("/work/random_inputs.npy",x)
