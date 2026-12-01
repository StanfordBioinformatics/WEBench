# WHY: Summarize saved EXECUTE results and record validation measurements; no network evaluation or weight fitting occurs.
import numpy as np, json, hashlib
D=json.load(open("/work/design.json"))
S=np.load("/work/normalized.npz")
summary=[]
global_max=0.
for n in [1,2,3]:
    P=np.load(f"/work/pass_{n}.npz")
    err=np.abs(P["answer__outputs"]-P["source__outputs"])
    hs=P["source__state"]/S["scale"]
    hg=P["answer__state"]
    logic=max(float(np.max(np.abs(hg[:,:,i]-hs[:,:,int(src)])))
              for src,i in D["dfa"].items())
    pulses=max(float(np.max(np.abs(hg[:,:,D[name][2]]-hs[:,:,src])))
               for name,src in [("c1",12),("c2",21)])
    counts={}
    for name,src in [("c1",33),("c2",27)]:
        a,b,p=D[name]; s=D["counter_scale"]
        delta=4*hg[:,:,a]/(3*s)-hg[:,:,b]/(6*s)-hs[:,:,src]
        counts[name]=[float(delta.min()),float(delta.max())]
    result=dict(pass_number=n,maximum=float(err.max()),
                per_output=err.max(axis=(0,1)).tolist(),
                rms=float(np.sqrt(np.mean(err**2))),
                failing_steps=int(np.count_nonzero(np.any(err>1e-4,axis=2))),
                automaton_error=logic,pulse_error=pulses,counter_error_ranges=counts)
    print(result)
    summary.append(result)
    global_max=max(global_max,float(err.max()))
print("Overall: 24 sequences x 4096 steps; maximum absolute output error =",global_max)
print("SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
json.dump(summary,open("/work/validation.json","w"),indent=2)
# The counter bound does not need a truncated Taylor approximation:
# for q=tanh(s*u)^2, 1-F'(u)=4*q^2*(2+q)/(3*(1+q)^2),
# so 0 <= F'(u) <= 1 and |F(u)-u| <= (8/15)*s^4*|u|^5.
print("Conservative analogue output bounds:",
      np.array([0,1.5*8+2*8+2*3,2*2+8,1.5*9+2*8+3])*D["analogue_scale"]**2/3)
