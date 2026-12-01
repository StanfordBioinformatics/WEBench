# WHY: Analyze EXECUTE outputs and document the construction's invariant/error argument.
import numpy as np, json
r=np.load("/work/pass_2.npz")
e=np.abs(r["answer__outputs"]-r["source__outputs"])
print("Pass 2 maximum output error:",e.max())
print("Per-output maxima:",e.max(axis=(0,1)))
print("RMS:",np.sqrt(np.mean(e**2)))
L=json.load(open("/work/gru_layout.json"))
d=np.load("/work/normalized.npz")
hs=r["source__state"]/d["scales"]
hg=r["answer__state"]
F={int(k):v for k,v in L["F"].items()}
print("FSM maximum discrepancy:",
      max(np.max(np.abs(hs[:,:,s]-hg[:,:,g])) for s,g in F.items()))
for bits,pulse,qsrc,psrc in [
    (L["bits1"],L["p1"],23,41),(L["bits2"],L["p2"],46,8)]:
    q=hg[:,:,bits]@np.array([2.**j for j in range(len(bits))])
    print("Counter",qsrc,"count discrepancy",np.max(np.abs(q-hs[:,:,qsrc])),
          "pulse discrepancy",np.max(np.abs(hg[:,:,pulse]-hs[:,:,psrc])))
proof = """
The 20 automaton coordinates are one-hot, with a startup constant.
Each normalized source transition's ReLU preactivation is 1 or <=0.
Reset gates threshold this at 1/2. Gate logits have margin at least 64,
and tanh(64) candidates give exactly 0 or 1 in float64.

For each even threshold N (82 or 152), represent q in binary and p=[q=N].
Let e be the binary incoming event. The source recurrence is
q' = q+e-N*p, p'=[q'=N], with 0<=q<=N.
When p=0, bit j flips iff e=1 and all j lower bits are 1.
When p=1, q=N: the added (j+1)*p term flips every set bit of N.
Every other bit above bit 0 remains zero, because N is even.
Bit 0 becomes e. Thus q'=e at reset, exactly as required.
The pulse reset gate directly thresholds q+e-N*p at N-1/2.
Induction establishes exact digital equivalence for arbitrary horizons.

The signed analogue delay replaces positive/negative pairs.
Each combined load+hold output is a sample-and-hold because pulses
are isolated; their spacings are at least 82 or 152 steps, respectively.
The startup pulse occurs once. Update gates are exactly 0 on loading
and exactly 1 otherwise, so holding introduces no time-dependent drift.

With a=2^-18, each analogue path has at most six tanh applications.
For |u|<=a, |tanh(u)-u|<=|u|^3/3. After decoding by 1/a,
a depth-d path has error <=d*a^2/3. Per-output real-arithmetic bounds:
(11,9,17.5,2)*a^2/3, all below 8.5e-11.
All digital arithmetic is exact on small binary integers. Analogue
roundoff occurs only along bounded-depth paths and output sums, not
across holding time. The margin to the 1e-4 requirement is ample.

EXECUTE validation: Pass 1 used eight random-law sequences of length
4096; Pass 2 used eight endpoint sequences of length 4096.
Neither pass reaches the second counter's overflow or the full horizon;
these cases are covered by the invariant argument, not measured tests.
"""
open("/work/design.txt","w").write(proof)
print("Recorded design and scope of testing in /work/design.txt")
