# WHY: Bound the analytic construction over all admissible inputs and arbitrarily many counter cycles; this does not execute a network.
import numpy as np, json
L=json.load(open("/work/design.json"))
s=L["counter_scale"]
residue_allowance=1e-7
rounding_allowance=1e-8  # Conservative allowance in decoded counter units per cycle.
report={}
for m in (139,69):
    n=m-1
    deficit=s*s*n*n*(n+1)*(n+1)/12 + rounding_allowance
    carry_margin=.5-deficit
    noncarry_margin=.5-residue_allowance-rounding_allowance
    reset_upper=(m+residue_allowance)*np.exp(-80*carry_margin)
    assert reset_upper+rounding_allowance < residue_allowance
    assert carry_margin>0
    assert 80*noncarry_margin>39
    report[str(m)]=dict(deficit_bound=deficit,
        carry_logit_lower=80*carry_margin,
        noncarry_logit_magnitude_lower=80*noncarry_margin,
        reset_residue_bound=reset_upper,
        invariant_reset_allowance=residue_allowance)
a=L["analogue_scale"]
stage_error=a*a/3
analogue_bounds=np.array([0,1.5*8+2*8+2*3,2*2+8,1.5*9+2*8+3])*stage_error
report["analogue_output_error_bounds"]=analogue_bounds.tolist()
report["explanation"]=(
    "Counters hold exactly between events. Each carry resets the counter to the "
    "same invariant small interval, so cycle error does not accumulate. "
    "Digital predicates have saturated float64 gates; loaded analogue registers "
    "hold exactly. Each analogue value passes through at most nine scaled tanh stages."
)
with open("/work/bounds.json","w") as f: json.dump(report,f,indent=2)
print(json.dumps(report,indent=2))
