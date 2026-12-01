# WHY: Construct the GRU analytically from the verified weight structure, without trajectory fitting.
import numpy as np, json
d=np.load("/work/normalized_source.npz")
A,B,b,R,c=[d[k] for k in ("W","U","b","V","c")]
st=json.load(open("/work/structure.json"))
fsm=st["fsm"]; groups=st["groups"]
H=49; K=128.0; amplitude=32.0; scale=2.0**-18
ih=np.zeros((3*H,3),dtype=np.float64)
hh=np.zeros((3*H,H),dtype=np.float64)
bi=np.zeros(3*H,dtype=np.float64)
bh=np.zeros(3*H,dtype=np.float64)
out=np.zeros((4,H),dtype=np.float64)
bi[:H]=64.0       # Default r=1 exactly in float64.
bi[H:2*H]=-64.0   # Default z=0 exactly in float64.

idx={f"fsm_{s}":i for i,s in enumerate(fsm)}
idx.update({"one":16,"initial":17,"pulse25":24,"pulse243":35,
            "initial_hold":44,"p_hold":45,"q_hold":46,"read":47,"unused":48})
for digit in range(2):
    for bit in range(3): idx[f"five_{digit}_{bit}"]=18+3*digit+bit
for digit in range(5):
    for bit in range(2): idx[f"three_{digit}_{bit}"]=25+2*digit+bit
for j in range(8): idx[f"delay_{j}"]=36+j
assert sorted(idx.values())==list(range(H))

def gate(unit,which,weights=None,bias=0.0,inputs=None):
    row=unit+(H if which=="z" else 0)
    ih[row]=0.; hh[row]=0.; bi[row]=K*bias; bh[row]=0.
    if weights:
        for j,v in weights.items(): hh[row,j]=K*v
    if inputs is not None: ih[row]=K*np.asarray(inputs)
def boolean(unit,weights,bias,inputs=None):
    gate(unit,"r",weights,bias,inputs)
    bh[2*H+unit]=amplitude
def linear_candidate(unit,weights=None,inputs=None,bias=0.):
    row=2*H+unit
    bi[row]=bias
    if weights:
        for j,v in weights.items(): hh[row,j]=v
    if inputs is not None: ih[row]=np.asarray(inputs)

# Automaton: normalized ReLU preactivations have values <=0 or exactly 1.
for si in fsm:
    i=idx[f"fsm_{si}"]
    assert set(np.flatnonzero(A[si])).issubset(set(fsm+[37]))
    weights={idx[f"fsm_{sj}"]:A[si,sj] for sj in fsm if A[si,sj]}
    if A[si,37]: weights[idx["one"]]=A[si,37]
    boolean(i,weights,b[si]-.5,B[si])
    out[:,i]=R[:,si]
linear_candidate(idx["one"],bias=amplitude)
boolean(idx["initial"],{idx["one"]:-1.},.5)

Btick={idx[f"fsm_{s}"]:1. for s in groups["B"]}

# Each base-five digit uses the code cycle:
# 000 -> 100 -> 110 -> 111 -> 011 -> 000.
# Successor bits are (not C, A, A and B).
# C-A equals 1 precisely at the terminal code 011, and is <=0 otherwise.
for digit in range(2):
    a,bb,cc=[idx[f"five_{digit}_{bit}"] for bit in range(3)]
    boolean(a,{cc:-1.},.5)
    boolean(bb,{a:1.},-.5)
    boolean(cc,{a:1.,bb:1.},-1.5)
    carry=dict(Btick)
    for lower in range(digit):
        carry[idx[f"five_{lower}_2"]]=1.
        carry[idx[f"five_{lower}_0"]]=-1.
    for unit in (a,bb,cc):
        gate(unit,"z",{j:-v for j,v in carry.items()},digit+.5)
pweights=dict(Btick)
for digit in range(2):
    pweights[idx[f"five_{digit}_2"]]=1.
    pweights[idx[f"five_{digit}_0"]]=-1.
boolean(idx["pulse25"],pweights,-2.5)

# Five ternary digits encode the second counter (243=3^5).
# Digit codes 00,10,01 have successor bits (not A and not B, A).
# A digit advances only when p=1 and all lower digits are terminal (01).
for digit in range(5):
    a,bb=[idx[f"three_{digit}_{bit}"] for bit in range(2)]
    boolean(a,{a:-1.,bb:-1.},.5)
    boolean(bb,{a:1.},-.5)
    carry={idx["pulse25"]:1.}
    for lower in range(digit): carry[idx[f"three_{lower}_1"]]=1.
    for unit in (a,bb):
        gate(unit,"z",{j:-v for j,v in carry.items()},digit+.5)
qweights={idx["pulse25"]:1.}
for digit in range(5): qweights[idx[f"three_{digit}_1"]]=1.
boolean(idx["pulse243"],qweights,-5.5)

# Eight signed analogue delay taps.
linear_candidate(idx["delay_0"],inputs=[0.,0.,scale])
for j in range(1,8):
    linear_candidate(idx[f"delay_{j}"],{idx[f"delay_{j-1}"]:1.})

# Holds load on the corresponding previous-step pulse; otherwise z=1 exactly.
for target,pulse,tap in [("initial_hold","initial",0),("p_hold","pulse25",7),
                         ("q_hold","pulse243",1)]:
    unit=idx[target]
    linear_candidate(unit,{idx[f"delay_{tap}"]:1.})
    gate(unit,"z",{idx[pulse]:-1.},.5)

# Gated delayed read, enabled by automaton states A, B, or C.
readweights={idx[f"fsm_{si}"]:1. for g in ("A","B","C") for si in groups[g]}
gate(idx["read"],"r",readweights,-.5)
linear_candidate(idx["read"],{idx["delay_7"]:1.})

# Algebraically compressed source readout.
out[:,idx["pulse25"]]=[2.,-1.,0.,-.5]
out[:,idx["pulse243"]]=[0.,-1.,0.,0.]
out[:,idx["delay_7"]]=np.array([0.,1.,0.,0.])/scale
out[:,idx["initial_hold"]]=np.array([0.,-.5,1.5,-.5])/scale
out[:,idx["p_hold"]]=np.array([0.,0.,1.,0.])/scale
out[:,idx["q_hold"]]=np.array([-2.,-.5,0.,0.])/scale
out[:,idx["read"]]=np.array([0.,0.,-2.,0.])/scale
answer=dict(W_ih=ih,W_hh=hh,b_ih=bi,b_hh=bh,V=out,c=c.copy())
for name,array in answer.items():
    assert array.dtype==np.float64 and np.all(np.isfinite(array))
    assert np.max(np.abs(array))<=2**20
np.savez("/work/answer.npz",**answer)
json.dump({"indices":idx,"K":K,"analogue_scale":scale,"groups":groups,
           "design":"Exact Boolean automaton; mod25 as two 5-cycles; mod243 as five ternary digits"},
          open("/work/gru_design.json","w"),indent=2)

# Domain-wide tanh truncation bounds: |tanh(u)-u| <= |u|^3/3.
# Delay/hold/read paths contain at most 9 tanh applications, not T.
path_bounds={"delay7":8*scale**2/3,"initial_hold":2*scale**2/3,
             "p_hold":9*scale**2/3,"q_hold":3*scale**2/3,
             "read":9*scale**2/3}
e=path_bounds
bounds=[2*e["q_hold"],
        e["delay7"]+.5*e["q_hold"]+.5*e["initial_hold"],
        e["p_hold"]+1.5*e["initial_hold"]+2*e["read"],
        .5*e["initial_hold"]]
print("Saved /work/answer.npz; active units: 48; padding: 1.")
print("Maximum weight magnitude:",max(np.max(np.abs(a)) for a in answer.values()))
print("Analytic truncation bounds per output (before floating-point rounding):",bounds)
