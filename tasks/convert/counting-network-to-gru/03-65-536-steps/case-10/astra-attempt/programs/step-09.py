# WHY: Verify the readout as an exact identity between weight matrices, including untested register terms.
import numpy as np, json, hashlib
src=np.load("/work/normalized_source.npz")
gru=np.load("/work/answer.npz")
st=json.load(open("/work/structure.json"))
meta=json.load(open("/work/gru_design.json"))
idx=meta["indices"]; scale=meta["analogue_scale"]
P=np.zeros((49,52))
for si in st["fsm"]: P[idx[f"fsm_{si}"],si]=1.
for name,si in [("one",37),("initial",15),("pulse25",41),("pulse243",7)]:
    P[idx[name],si]=1.
for j,(pos,neg) in enumerate(zip(st["pos"],st["neg"])):
    P[idx[f"delay_{j}"],pos]=scale
    P[idx[f"delay_{j}"],neg]=-scale
for name,positive,negative in [
    ("initial_hold",[33,48],[47,21]),
    ("p_hold",[1,42],[38,0]),
    ("q_hold",[50,43],[13,18]),
    ("read",[22],[4])]:
    P[idx[name],positive]=scale
    P[idx[name],negative]=-scale
residual=gru["V"]@P-src["V"]
assert np.array_equal(residual,np.zeros_like(residual))
assert np.array_equal(gru["c"],src["c"])
print("Exact readout weight-identity residual:",np.max(np.abs(residual)))
print("File SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
text="""Construction certificate:
- Normalized FSM transitions are Boolean conjunctions; the startup term is 1-one.
- Two quinary digits encode mod25. Codes: 000,100,110,111,011.
  Successor bits: (not C,A,A and B); terminal predicate: C-A=1.
- Five ternary digits encode mod243. Codes: 00,10,01.
  Successor bits: (not A and not B,A); terminal predicate: B=1.
- Every digit advances exactly on its tick and lower-digit carry.
  Output pulses are the corresponding pre-update terminal/tick conjunctions.
- All logical gate arguments have magnitude at least 64, and candidate
  Boolean magnitude is 32, yielding exact 0/1 values with the stated
  float64 tanh-based sigmoid. This is invariant for arbitrary horizon.
- Signed delay scale is 2^-18. Every analogue path has at most 9 tanh
  applications. Holds have z=1 exactly between loads, so error cannot drift.
- Source gate-plus-memory pairs implement the same holds: on a load
  the old memory clears; otherwise their sum is preserved. Pulses are
  nonconsecutive (25 and 6075 minimum periods; startup occurs once).
- The compressed linear readout identity V_gru @ P == V_source_normalized
  was checked exactly, with equal output biases.
Measurements: EXECUTE pass 1, eight sequences of 4096 steps; maximum
output error 1.4552004046208822e-10. No Boolean/counter-state mismatch.
No 65536-step execution or second-counter rollover was empirically tested.
"""
open("/work/construction_certificate.txt","w").write(text)
print("Saved /work/construction_certificate.txt")
