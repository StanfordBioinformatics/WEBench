# WHY: Analyze saved EXECUTE outputs and states, correcting the previous
# analysis-only syntax error. No networks are run and no weights are changed.
import numpy as np, json
norm=np.load("/work/normalized.npz")
scale=norm["scale"]
with open("/work/design.json") as f: m=json.load(f)
summary=[]
for p in (1,2,3):
    d=np.load(f"/work/pass_{p}.npz")
    print("Pass",p,"keys",d.files)
    ys,yh=d["source__outputs"],d["answer__outputs"]
    hs=d["source__state"]/scale
    hh=d["answer__state"]
    err=np.abs(yh-ys)
    rec=dict(pass_number=p,maximum=float(err.max()),
             per_output=err.max(axis=(0,1)).tolist(),
             per_sequence=err.max(axis=(1,2)).tolist(),
             prefix_256=float(err[:,:256].max()),
             prefix_4096=float(err.max()),
             rms=float(np.sqrt(np.mean((yh-ys)**2))),
             violating_steps=int(np.count_nonzero(np.any(err>1e-4,axis=2))))
    print(json.dumps(rec,indent=2))
    autoerr=0.0
    for src,dst in m["automaton"].items():
        delta=hh[:,:,int(dst)]-hs[:,:,int(src)]
        autoerr=max(autoerr,float(np.max(np.abs(delta))))
    print("Automaton state maximum error:",autoerr)
    for name,src in (("constant",12),("once_pulse",21),("pulse1",32),("pulse2",8)):
        print(name,"state maximum error",float(np.max(np.abs(hh[:,:,m[name]]-hs[:,:,src]))))
    for q,pulse,source_q,period in (("counter1",32,41,85),("counter2",8,16,109)):
        reference=hs[:,:,source_q]-period*hs[:,:,pulse]
        diff=hh[:,:,m[q]]/m["counter_scale"]-reference
        print(q,"count representation error interval",float(diff.min()),float(diff.max()))
    for name,pos,pg,neg,ng in (("hold_once",24,28,27,7),
                             ("hold_counter1",0,25,36,39),
                             ("hold_counter2",15,30,20,19)):
        reference=hs[:,:,pos]+hs[:,:,pg]-hs[:,:,neg]-hs[:,:,ng]
        delta=hh[:,:,m[name]]/m["analogue_scale"]-reference
        print(name,"maximum analogue error",float(np.max(np.abs(delta))))
    summary.append(rec)
with open("/work/test_summary.json","w") as f: json.dump(summary,f,indent=2)
