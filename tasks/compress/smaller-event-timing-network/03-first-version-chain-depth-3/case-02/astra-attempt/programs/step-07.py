# WHY: Analyze EXECUTE results and verify static target parameters; record the algebraic all-step argument without running a recurrence.
import numpy as np

r = np.load("/work/pass_2.npz")
source = r["source__outputs"][0]
candidate = r["answer__outputs"][1]
print("Pass 2 maximum absolute error:", np.max(np.abs(source-candidate)))
print("Pass 2 per-output maximum errors:", np.max(np.abs(source-candidate), axis=0))
print("Pass 2 exact equality:", np.array_equal(source, candidate))
for j in range(4):
    print(f"Diagnostic source output {j}: observed values/counts",
          np.unique(source[:, j], return_counts=True))

net = np.load("/work/answer.npz")
d = np.load("/work/algebraic_design.npz")
assert set(net.files) == {"W", "b", "V", "c", "h0"}
for name in net.files:
    a = net[name]
    assert a.dtype == np.float64
    assert np.all(np.isfinite(a))
    assert np.max(np.abs(a)) <= 1e12
    assert np.array_equal(a, np.rint(a))
assert np.array_equal(net["h0"][::2], d["periods"]-1-d["phases"])
assert np.array_equal(net["h0"][1::2], np.zeros(4))
for j, L in enumerate(d["periods"]):
    k = 2*j
    assert np.array_equal(net["W"][k:k+2, k:k+2], [[1, -L], [1, -L]])
    assert np.array_equal(net["b"][k:k+2], [1, 3-L])
print("All target entries are integers; maximum absolute entry:",
      max(np.max(np.abs(net[n])) for n in net.files))

proof = """
ALGORITHMIC DESIGN CERTIFICATE (no trajectory evaluation)

The exact positive diagonal normalization and output-ancestry identities
were checked against the supplied weights in the construction and identity
blocks.

Clock identity:
For integer L>=3, the pair
    p'=relu(p+1-Lq), q'=relu(p+3-L-Lq)
preserves p in {0,...,L-1}, q=1 iff p=L-1.
On the three regions p<=L-3, p=L-2, and p=L-1, respectively,
the transition increments without a pulse, increments with a pulse,
or resets to zero. Thus its pulse phase is L-1-p_initial modulo L.

Delay identity:
On that invariant set, relu(Lq-p)=q.

Event-counter identity:
For p'=relu(p+e-Mq), q'=relu(p+e-Mq-(M-1)), with binary e,
the invariant is p in {0,...,M}, q=1 iff p=M.
Let r=p-Mq. Then 0<=r<M, p'=r+e, and q'=1 iff r+e=M.
Consequently r'=(r+e) mod M.
For periodic input with first phase f and period P, starting with
q=0 and residue r, output pulses have first phase
f+(M-r-1)P+1 and period MP.

Coincidence identity:
For binary x,y, relu(x+y-1) is their conjunction.

Source autonomous clocks have (period, pulse phase)
a=(7,4), b=(6,3), d=(13,11).
Delay and conjunction give e phase 52 modulo 78.
The first modulus-5 counter, initial residue 3, gives qu phase 131
modulo 390.
The second modulus-5 counter, initial residue 3, gives qv phase 522
modulo 1950.
The final coincidence g has phase 4423 modulo 13650.
The modulus-7 counter, initial residue 1, gives qw phase 72674
modulo 95550.
All first phases are positive, the delayed initial units are zero,
and the CRT coincidences occur after their constituent first pulses,
so these periodic descriptions also have the correct initial prefixes.

The source readout is (3+3qu, -3+4e, -3+2qw, 5g).
The target contains four clocks with those periods and phases,
and uses the identical offsets and amplitudes.

All target arithmetic is on bounded integers below 2^18 in magnitude.
Source ancestral states lie on bounded dyadic lattices preserved by
the displayed identities. Thus the identities are exact in float64.

EXECUTE evidence:
Pass 1 compares the supplied source initial state and submitted target
initial state through step 1024.
Pass 2 compares independently chosen diagnostic initial residues and
their algebraically transformed target parameters through step 1024.
The full 191200-step equality is inferred from the identities, not
claimed as an executed test.
"""
with open("/work/design_certificate.txt", "w") as f:
    f.write(proof)
print("Saved algebraic certificate; /work/answer.npz remains unchanged.")
