# WHY: Summarize already-returned EXECUTE measurements and document the analytic construction.
import numpy as np
K = np.load('/work/canonical.npz')
overall = 0.
for i in (1,2,3):
    p = np.load(f'/work/pass_{i}.npz')
    e = np.abs(p['source__outputs']-p['answer__outputs'])
    src = p['source__state']/K['scale']
    dst = p['answer__state']
    overall = max(overall,float(e.max()))
    print(f"Pass {i}: maximum={e.max():.12g}, RMS={np.sqrt(np.mean(e**2)):.12g}")
    print("  per output:",e.max(axis=(0,1)))
    print("  steps over tolerance:",np.count_nonzero(e.max(axis=2)>1e-4))
    print("  FSM error:",np.max(np.abs(src[:,:,K['fsm']]-dst[:,:,:16])))
    print("  pulse error:",np.max(np.abs(src[:,:,6]-dst[:,:,27])))
    print("  pulses per sequence:",src[:,:,6].sum(axis=1))
    print("  second-counter pulse count:",src[:,:,47].sum())
E = 256*1e-8*77**3/3
print("Overall maximum:",overall)
print("Counter drift upper bound:",E)
print("True-pulse reset logit lower bound:",100*(77-E-76.4))
print("Non-pulse reset logit upper bound:",100*(76-76.4))
notes = """
Construction is derived solely from the source weights.
31 active coordinates, 19 zero coordinates, total H=50.
Digital states: normalized source's 16 transition indicators, a constant,
an initial pulse, and the first counter's event pulse.
Analogue coordinates: signed eight-position delay, first-input hold,
first-counter hold, and automaton-gated delay readout, scaled by 1e-5.
Counter accumulation uses scale 1e-4. Tanh is 1-Lipschitz and
0 <= u-tanh(u) <= u^3/3 for u>=0. Inductively its decoded error is
one-sided and no larger than 256*1e-8*77^3/3 < .390.
The pulse's reset logit is <= -40 on non-pulses and >21 on pulses.
With the specified float64 gates this yields exact 0/1 pulse candidates.
The source's second counter needs 95 pulses separated by at least 77
steps; it cannot fire at horizon 256. Its associated hold remains zero.
Analogue delay paths involve at most nine tanh evaluations per sampled
value, and update=1 retains held values without further tanh distortion.
The largest analogue output error bound is 4e-10, excluding rounding.
No weights were changed based on EXECUTE results.
EXECUTE passes 1 and 2: 16 independent random length-256 sequences.
EXECUTE pass 3: eight constant-sign, analogue-endpoint length-256 sequences.
"""
open('/work/design.txt','w').write(notes)
