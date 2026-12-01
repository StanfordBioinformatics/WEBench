# WHY: Summarize recorded EXECUTE comparisons and document the unchanged design.
import numpy as np, json
design=json.load(open("/work/design.json"))
scale=np.load("/work/normalized_source.npz")["scales"]
records={}
for number in (1,2):
    p=np.load(f"/work/pass_{number}.npz")
    e=p["answer__outputs"]-p["source__outputs"]
    src=p["source__state"]/scale
    gru=p["answer__state"]
    record={
        "maximum_absolute_error":float(np.max(np.abs(e))),
        "per_output_maximum":np.max(np.abs(e),axis=(0,1)).tolist(),
        "per_sequence_maximum":np.max(np.abs(e),axis=(1,2)).tolist(),
        "rms":float(np.sqrt(np.mean(e*e))),
        "steps_exceeding_tolerance":int(np.count_nonzero(np.any(np.abs(e)>1e-4,axis=2))),
        "counter_pulse_maximum_error":float(np.max(np.abs(src[:,:,45]-gru[:,:,design["pulse"]]))),
        "counter_value_maximum_error":float(np.max(np.abs(src[:,:,39]-gru[:,:,design["count"]]/design["counter_scale"]))),
        "slow_pulse_maximum":float(np.max(src[:,:,7]))
    }
    records[str(number)]=record
    print("Pass",number,json.dumps(record,indent=2))
with open("/work/measurements.json","w") as f:
    json.dump(records,f,indent=2)
text="""Design for T <= 256.
The source was normalized using a power-of-two diagonal coordinate change.
Twelve one-hot automaton cells are implemented with saturated reset gates.
A constant cell and an initial-pulse cell handle initialization.
Eight signed small-signal cells represent the paired ReLU delay lines.
Two update-gated signed registers replace the once-loaded and fast-counter-loaded
pairs of source sample-and-hold registers. Another signed cell implements the
gated readout.
The fast counter has period 49. Its count is represented at scale 2^-13,
with the pulse detected at the half-integer threshold 48.5.
For 256 steps, a conservative count-error bound is 0.158946, keeping the
pulse reset-gate logit magnitude above 43.6.
The period-136 cascaded counter cannot fire within this horizon: at most
five fast pulses can occur. Its pulse and register contributions are zero.
Analogue scale is 2^-16. Saturated update gates preserve captured values.
There are 27 used cells and 19 zero cells, totaling exactly 46.
No weights were fitted or changed using EXECUTE results.
The hidden grading sequences were not available or tested.
"""
open("/work/design_notes.txt","w").write(text)
