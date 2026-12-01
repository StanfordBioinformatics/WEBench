# WHY: Compare saved EXECUTE results; no weights are fitted or changed.
import numpy as np, json
N=2.777888055906951
sp=[1,5,8,11,14]
ap=[2,6,9,12,15]
bp=[3,7,10,13,16]
def output(passid,key):
    return np.load(f"/work/pass_{passid}.npz")[key]
Y=np.concatenate([output(p,"source__outputs") for p in sp])
H=np.concatenate([output(p,"source__hidden") for p in sp])
metrics={}
for name,ps in [("a12",ap),("b12",bp)]:
    y=np.concatenate([output(p,f"cand_{name}__outputs") for p in ps])
    es=np.mean((y-Y)**2,axis=1)
    er=np.sqrt(es)/N
    m={"n":len(es),"relative_rms":float(np.sqrt(es.mean())/N),
       "relative_rms_upper":float(np.sqrt(es.mean()+1.96*es.std(ddof=1)/np.sqrt(len(es)))/N),
       "max_relative_error":float(er.max()),
       "class_disagreements":int(np.sum(y.argmax(1)!=Y.argmax(1))),
       "tail_count":int(np.sum(er>.1))}
    metrics[name]=m
    print(name,m)
    print("relative error quantiles:",np.quantile(er,[.5,.9,.95,.99,1]))
P=np.load("/work/partition.npz")
print("active-assumption violations by unit:",
      [(int(i),int(np.sum(H[:,i]<0)),float(H[:,i].min())) for i in P["active"]])
print("inactive-assumption violations by unit:",
      [(int(i),int(np.sum(H[:,i]>0)),float(H[:,i].max())) for i in P["inactive"]])
with open("/work/comparison80.json","w") as f: json.dump(metrics,f,indent=2)
