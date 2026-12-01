# WHY: Construct a GRU analytically from the normalized circuit, then prepare inputs
# for EXECUTE. No network is run or fitted here.
import numpy as np, json
S=np.load("/work/normalized_source.npz")
names=S["names"].tolist()
ix={s:i for i,s in enumerate(names)}
auto=["CB_pp","BB_pp","BA_mp","CB_mp","CA_pm","AB_mp",
      "AC_pm","BB_mm","AB_pp","AC_mm","BC_pm","CC_mm"]
labels=auto+["clock","boot","qA","pulseA","qB","pulseB"]+[
    f"delay{i}" for i in range(6)]+["read","reg0","regA","regB"]
p={s:i for i,s in enumerate(labels)}
H=44
wih=np.zeros((3*H,3),dtype=np.float64)
whh=np.zeros((3*H,H),dtype=np.float64)
bih=np.zeros(3*H,dtype=np.float64)
bhh=np.zeros(3*H,dtype=np.float64)
out=np.zeros((4,H),dtype=np.float64)
bih[:H]=80.0
bih[H:2*H]=-80.0
K=128.0
G=1e6
alpha=2.0**-18

# Each normalized automaton preactivation is an integer <=1, with ReLU in {0,1}.
for name in auto:
    i=p[name]; j=ix[name]
    wih[i]=K*S["U"][j]
    for k in np.flatnonzero(S["W"][j]):
        assert names[k] in p
        whh[i,p[names[k]]]=K*S["W"][j,k]
    bih[i]=K*(S["b"][j]-.5)
    bhh[2*H+i]=40.
    out[:,i]=S["V"][:,j]

# Constant clock and a one-step boot pulse.
bih[2*H+p["clock"]]=40.
i=p["boot"]
whh[i,p["clock"]]=-K
bih[i]=K/2
bhh[2*H+i]=40.

groups={
"A":["BA_mp","CA_pm"],
"B":["CB_pp","BB_pp","CB_mp","AB_mp","BB_mm","AB_pp"],
"C":["AC_pm","AC_mm","BC_pm","CC_mm"]}
def counter(qname,pname,event_names,modulus,eps):
    q=p[qname]; pulse=p[pname]
    ev=[p[s] for s in event_names]
    # Overflow threshold is q_previous/eps + event >= modulus-1/2.
    whh[q,q]=-G
    whh[q,ev]=-G*eps
    bih[q]=G*eps*(modulus-.5)
    # Hold the counter exactly between events.
    whh[H+q,ev]=-K
    bih[H+q]=K/2
    whh[2*H+q,q]=1.
    whh[2*H+q,ev]=eps
    # Emit the same overflow decision as an exact Boolean.
    whh[pulse,q]=G
    whh[pulse,ev]=G*eps
    bih[pulse]=-G*eps*(modulus-.5)
    bhh[2*H+pulse]=40.
    out[:,pulse]=S["V"][:,ix[pname]]
counter("qA","pulseA",groups["B"],64,2e-4)
counter("qB","pulseB",["pulseA"],98,1.4e-4)

# Six signed analogue delay states.
wih[2*H+p["delay0"],2]=alpha
for j in range(1,6):
    whh[2*H+p[f"delay{j}"],p[f"delay{j-1}"]]=1.
out[:,p["delay5"]]=S["V"][:,ix["plus5"]]/alpha
assert np.array_equal(S["V"][:,ix["minus5"]],-S["V"][:,ix["plus5"]])

# Gated delayed readout.
i=p["read"]
bih[i]=-K/2
whh[i,[p[s] for s in groups["A"]]]=K
whh[2*H+i,p["delay5"]]=1.
out[:,i]=S["V"][:,ix["read_plus"]]/alpha

# Signed sample-and-hold registers replace each positive/negative load/hold pair.
for reg,load,delay,pos,neg,loadpos,loadneg in [
    ("reg0","boot","delay0","hold0_plus","hold0_minus","load0_plus","load0_minus"),
    ("regA","pulseA","delay1","holdA_plus","holdA_minus","loadA_plus","loadA_minus"),
    ("regB","pulseB","delay3","holdB_plus","holdB_minus","loadB_plus","loadB_minus")]:
    i=p[reg]
    bih[H+i]=K/2
    whh[H+i,p[load]]=-K
    whh[2*H+i,p[delay]]=1.
    col=S["V"][:,ix[pos]]
    assert np.array_equal(col,S["V"][:,ix[loadpos]])
    assert np.array_equal(-col,S["V"][:,ix[neg]])
    assert np.array_equal(-col,S["V"][:,ix[loadneg]])
    out[:,i]=col/alpha

arrays=dict(W_ih=wih,W_hh=whh,b_ih=bih,b_hh=bhh,V=out,c=S["c"].copy())
assert all(a.dtype==np.float64 and np.isfinite(a).all()
           and np.max(np.abs(a))<=2**20 for a in arrays.values())
np.savez("/work/answer.npz",**arrays)
with open("/work/design.json","w") as f:
    json.dump(dict(labels=labels,source_names=names,alpha=alpha,
                   counter_scales=[2e-4,1.4e-4],groups=groups),f,indent=2)
print("Active units:",len(labels),"of",H)
print("Largest weight:",max(float(np.max(np.abs(a))) for a in arrays.values()))

rng=np.random.default_rng(614729)
x=np.empty((8,4096,3),dtype=np.float64)
x[:,:,:2]=2*rng.integers(0,2,size=(8,4096,2))-1
x[:,:,2]=(2*rng.integers(0,128,size=(8,4096))-127)/128
x[6,:,:2]=1.
x[6,:,2]=np.resize(np.array([-1.,1.,0.,.5,-.5]),4096)
x[7,:,:2]=np.resize(np.array([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]]),(4096,2))
x[7,:,2]=np.linspace(-1.,1.,4096)
np.save("/work/test_inputs.npy",x)
print("Prepared 6 public-law sequences and 2 deterministic stress sequences.")
