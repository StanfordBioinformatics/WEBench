# WHY: Analyze the second EXECUTE pass and document the fixed construction.
import numpy as np
R = np.load("/work/pass_2.npz")
D = np.load("/work/canonical.npz")
P = np.load("/work/design_parameters.npz")
S = R["source__state"]/D["scales"][None,None,:]
G = R["answer__state"]
e = R["answer__outputs"]-R["source__outputs"]
print("Pass 2 maximum output error:",np.max(np.abs(e)))
print("Per-output maxima:",np.max(np.abs(e),axis=(0,1)))
print("Per-sequence maxima:",np.max(np.abs(e),axis=(1,2)))
print("RMS error:",np.sqrt(np.mean(e*e)))
print("Automaton difference:",np.max(np.abs(G[:,:,:16]-S[:,:,P["auto"]])))
print("Pulse differences:",
      np.max(np.abs(G[:,:,19]-S[:,:,32])),
      np.max(np.abs(G[:,:,21]-S[:,:,8])))
print("Source pulse counts:",S[:,:,32].sum(axis=1),S[:,:,8].sum(axis=1))
print("First-register change after loading:",
      np.max(np.abs(G[:,2:,26]-G[:,1:2,26])))

text = """Construction:
16 binary automaton edge units, constant and startup pulse, two modulo
counters with pulse units, three signed delays, one gated delay read,
three signed sample-and-hold registers, and 16 zero padding units.

All weights were determined from the source weights, before EXECUTE.
The automaton gates threshold normalized integer preactivations at 1/2.

For a source counter (q,p) of modulus M, m=q-M*p obeys
m'=m+event-M*p', with p'=1 iff m+event >= M.
The GRU stores a scaled approximation to m. It freezes exactly when
event=0 and resets to zero on rollover. Between resets, after n increments,
the count-unit error is bounded by delta^2*(n*(n+1)/2)^2/3,
where delta=2^-13. The rollover gate-logit margins are at least
55.897 for M=85 and 41.973 for M=109. Both saturate the specified
float64 sigmoid to exact binary values. Roundoff is negligible
compared with these margins. This argument is independent of horizon.

Combining each ReLU positive/negative load-and-storage pair gives a
signed sample-and-hold. Exact update gates prevent any hold drift.
Analogue states use scale 2^-18 and traverse at most four tanh operations;
the largest analytic output error bound, apart from roundoff, is 6.31e-11.

Measured: EXECUTE Passes 1 and 2 each compared source and submission
on eight sequences of length 4096. Pass 1 used the public random law;
Pass 2 used structured sign patterns and analogue endpoints/grid values.
The full 65536-step horizon and second-counter rollovers were not executed.
Their correctness relies on the horizon-independent counter/hold argument.
"""
open("/work/design_notes.txt","w").write(text)
