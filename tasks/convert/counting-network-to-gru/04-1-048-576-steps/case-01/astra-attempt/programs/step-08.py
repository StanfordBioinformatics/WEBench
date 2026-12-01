# WHY: Analyze diagnostic EXECUTE measurements and combine the already-derived, horizon-independent error bounds; do not modify weights.
import numpy as np, json, hashlib
p=np.load("/work/pass_2.npz")
h=p["counter_clock_probe__state"]
z=p["counter_clock_probe__update_gate"]
r=p["counter_clock_probe__reset_gate"]
wrap=h[:,:,21]>0.5
print("Slow wraps per sequence:",wrap.sum(axis=1))
print("Measured true slow-flag range:",h[:,:,21][wrap].min(),h[:,:,21][wrap].max())
print("Maximum false slow flag:",h[:,:,21][~wrap].max())
print("Maximum normalized reset residual:",(h[:,:,20][wrap]/4.5e-5).max())
print("Slow reset-gate range at wraps:",r[:,:,20][wrap].min(),r[:,:,20][wrap].max())
observed_intervals=[]
for seq in range(len(h)):
    at=np.flatnonzero(wrap[seq])
    for left,right in zip(at[:-1],at[1:]):
        observed_intervals.append(np.count_nonzero(z[seq,left+1:right+1,20]==0.0))
print("Observed clocked updates between wraps:",np.unique(observed_intervals))
for unit,name in [(29,"initial hold"),(30,"fast hold"),(31,"slow hold")]:
    frozen=z[:,1:,unit]==1.0
    drift=np.abs(h[:,1:,unit]-h[:,:-1,unit])
    print(name,"update gate values",np.unique(z[:,:,unit]),
          "maximum movement on a hold step",drift[frozen].max(),
          "number of loads",np.count_nonzero(z[:,:,unit]==0.0))

m=json.load(open("/work/design.json"))
ef=m["counter_certificate"][0]["false_flag_bound"]
es=m["counter_certificate"][1]["false_flag_bound"]
ea=m["analogue_scale"]**2/3
bound=np.array([14.5,31.0,0.0,6.0])*ea
bound+=np.array([0.0,0.0,2.0,0.5])*ef
bound+=np.array([0.5,1.0,0.0,0.0])*es
print("Combined analytic nonlinearity bounds per output:",bound)
print("Conservative bound with additional arithmetic allowance:",bound+1e-7)
sha=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert sha==json.load(open("/work/pass1_summary.json"))["sha256"]
print("Answer is unchanged:",sha)
notes="""Weight-derived design:
- Sixteen one-hot transition indicators implement the normalized four-state automaton.
- A startup constant and pulse handle the initial D state and second-step load.
- Event-driven modulo-55 and modulo-176 counters store scaled residues.
  Their reset and pulse thresholds separate the final integer residue from the others.
  Per-cycle interval bounds close under reset, so no horizon-dependent count drift occurs.
- Six signed delay cells and one gated-read cell replace positive/negative ReLU pairs.
- Three update-gated hold cells replace the source's load-plus-register pairs.
  Update gates saturate to exactly one between loads; no recurrent tanh is applied to a held value.
- All unused units stay zero.
Evidence:
Pass 1 compared the unchanged answer and source on eight 4096-step sequences.
Pass 2 used only a diagnostic rewiring of the slow counter's event source, to exercise
slow wraps and hold loads within the EXECUTE length limit. It was not a source comparison.
No weights were selected or adjusted using these measurements.
The full 1048576-step horizon was not executed; long-horizon behavior is supported by
the per-cycle invariant and exact hold freezing.
"""
open("/work/design_notes.txt","w").write(notes)
