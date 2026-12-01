# WHY: Construct the GRU directly from the recovered circuit, with no behavioral fitting.
import numpy as np, json
S=np.load("/work/source_weights.npz")
info=json.load(open("/work/circuit.json"))
digital=info["digital"]
scales={int(k):v for k,v in info["scales"].items()}
groups=info["groups"]
H=52
P={
    "W_ih":np.zeros((3*H,3),dtype=np.float64),
    "W_hh":np.zeros((3*H,H),dtype=np.float64),
    "b_ih":np.zeros(3*H,dtype=np.float64),
    "b_hh":np.zeros(3*H,dtype=np.float64),
    "V":np.zeros((4,H),dtype=np.float64),
    "c":S["c"].copy()
}
Wi,Wh,bi,bh=P["W_ih"],P["W_hh"],P["b_ih"],P["b_hh"]
# Defaults: reset=1, update=0.
bi[:H]=64.
bi[H:2*H]=-64.
A=0.5
alpha=np.arctanh(A)
gain=96.
mapping={src:j for j,src in enumerate(digital)}
const=20
first=21
counter=22
pulse=23
delay=list(range(24,29)) # x_t through x_(t-4)
readout=29
initial_hold=30
counter_hold=31
mapping[29]=const

# One-hot automaton: threshold the normalized source preactivation at 1/2.
for src in digital:
    j=mapping[src]
    Wi[j]=gain*S["U"][src]/scales[src]
    bi[j]=gain*(S["b"][src]/scales[src]-0.5)
    for k in np.flatnonzero(S["W"][src]):
        Wh[j,mapping[int(k)]]=gain*S["W"][src,k]*scales[int(k)]/(scales[src]*A)
    bh[2*H+j]=alpha
    P["V"][:,j]=S["V"][:,src]*scales[src]/A

# Constant flag and first-step pulse.
bi[2*H+const]=alpha
bi[first]=gain*0.5
Wh[first,const]=-gain/A
bh[2*H+first]=alpha

# First modulo-82 counter, centered at 41 after initialization.
sc=2.0**-14
gc=64.
event=groups[2]+groups[3]
Wh[2*H+counter,counter]=1.
for src in event:
    Wh[2*H+counter,mapping[src]]=sc/A
Wh[2*H+counter,pulse]=-82*sc/A
Wh[2*H+counter,const]=41*sc/A
bi[2*H+counter]=-41*sc

# Pulse threshold q + event - 82*p > 81.5.
bi[pulse]=-81.5*gc
Wh[pulse,counter]=gc/sc
Wh[pulse,const]=41*gc/A
Wh[pulse,pulse]=-82*gc/A
for src in event:
    Wh[pulse,mapping[src]]=gc/A
bh[2*H+pulse]=alpha
P["V"][3,pulse]=-1/A

# Signed analogue delay line.
sa=2.0**-16
Wi[2*H+delay[0],2]=sa
for j,k in zip(delay[1:],delay[:-1]):
    Wh[2*H+j,k]=1.
P["V"][2,delay[4]]=2/sa

# Read delay five only when the previous automaton state is in A or D.
bi[readout]=-gain*0.5
for src in groups[0]+groups[3]:
    Wh[readout,mapping[src]]=gain/A
Wh[2*H+readout,delay[4]]=1.
P["V"][:,readout]=np.array([0.,.5,-1.,0.])/sa

# Load at step two, then preserve the stored value with update=1.
bi[H+initial_hold]=gain*0.5
Wh[H+initial_hold,first]=-gain/A
Wh[2*H+initial_hold,delay[0]]=1.
P["V"][:,initial_hold]=np.array([-1.5,0.,0.,1.])/sa

# Load delay three when the preceding counter pulse is active.
bi[H+counter_hold]=gain*0.5
Wh[H+counter_hold,pulse]=-gain/A
Wh[2*H+counter_hold,delay[2]]=1.
P["V"][:,counter_hold]=np.array([2.,0.,0.,0.])/sa

# Remaining 20 cells have zero candidate and zero output coefficients.
assert set(P)=={"W_ih","W_hh","b_ih","b_hh","V","c"}
assert all(a.dtype==np.float64 and np.isfinite(a).all() and np.max(np.abs(a))<=2**20 for a in P.values())
np.savez("/work/answer.npz",**P)
json.dump({"source_to_gru":mapping,"constant":const,"first":first,
           "counter":counter,"pulse":pulse,"delay":delay,"readout":readout,
           "initial_hold":initial_hold,"counter_hold":counter_hold,
           "counter_scale":sc,"analogue_scale":sa,"digital_amplitude":A},
          open("/work/gru_design.json","w"))
# Scalar error inequalities, not evaluations of a network.
drift_bound=256*(41.03**3)*(sc**2)/3
pulse_arg_margin=gc*(0.5-drift_bound)
analogue_bound=16*sa**2/3
print("Maximum parameter magnitude:",max(np.max(np.abs(a)) for a in P.values()))
print("Counter drift bound (counts):",drift_bound)
print("Minimum pulse-logit margin:",pulse_arg_margin)
print("Analogue output-error bound:",analogue_bound)
print("Active cells:",32,"of",H)
