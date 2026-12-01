# WHY: Measure the second EXECUTE pass and bound counter-detection robustness from design equations.
import numpy as np, json
p=np.load("/work/pass_2.npz")
a=np.load("/work/normalized.npz")
m=json.load(open("/work/design.json"))
e=p["answer__outputs"]-p["source__outputs"]
print("Pass 2 maximum absolute error:",np.max(np.abs(e)))
print("Per-output maxima:",np.max(np.abs(e),axis=(0,1)))
print("RMS error:",np.sqrt(np.mean(e*e)))
print("Steps exceeding 1e-4:",np.count_nonzero(np.max(np.abs(e),axis=2)>1e-4))
src=p["source__state"]/a["scales"][None,None,:]
dst=p["answer__state"]
print("Automaton discrepancy:",
      np.max(np.abs(dst[:,:,:20]-src[:,:,a["auto"]])))
for oc,op,kc,kp,info in [
    (12,6,"count1","pulse1",m["counters"][0]),
    (7,33,"count2","pulse2",m["counters"][1])]:
    print("Modulus",info["modulus"],
          "encoding discrepancy",
          np.max(np.abs(dst[:,:,m[kc]]-(1.-info["alpha"]**src[:,:,oc]))),
          "pulse discrepancy",np.max(np.abs(dst[:,:,m[kp]]-src[:,:,op])),
          "maximum count",np.max(src[:,:,oc]))
    # Conservative per-update and reset roundoff allowances, not a network rollout.
    # Holds are exact; a reset begins each block of at most modulus increments.
    encoding_error_bound=1.e-12+info["modulus"]*1.e-13
    logit_margin=info["minimum_detection_logit"]-65536.*encoding_error_bound-1.e-8
    print("Conservative encoding-error allowance:",encoding_error_bound)
    print("Remaining carry-detection logit margin:",logit_margin)
print("No weights have changed since construction.")
