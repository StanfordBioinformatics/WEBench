# WHY: Report validation metrics for the already-fixed merge and audit its file contents;
# this code does not modify or select weights.
import numpy as np, json, hashlib
sources={s:np.concatenate([np.load(f"/work/pass_{i}.npz")[s+"__outputs"]
                          for i in range(2,6)],axis=0) for s in ["A","B"]}
pred=np.concatenate([np.load(f"/work/pass_{i}.npz")["answer__outputs"]
                     for i in [6,7]],axis=0)
report={}
for j,s in enumerate(["A","B"]):
    y=sources[s]; yh=pred[:,:,4*j:4*j+4]
    for label,sl in [("E",slice(None)),("F",slice(192,None))]:
        a=y[:,sl]; b=yh[:,sl]
        num=np.sum((a-b)**2,axis=(1,2))
        den=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
        key=label+"_"+s
        report[key]={"estimate":float(np.sqrt(ratio)),
                     "upper95":float(np.sqrt(ratio+1.96*se))}
        print(key,report[key])
assert np.all(np.isfinite(pred))
f=np.load("/work/answer.npz")
expected={"W_ih":(168,8),"W_hh":(168,56),"b_ih":(168,),"b_hh":(168,),
          "V":(8,56),"c":(8,)}
assert set(f.files)==set(expected)
for k,shape in expected.items():
    assert f[k].shape==shape and f[k].dtype==np.float64
    assert np.all(np.isfinite(f[k])) and np.max(abs(f[k]))<=1e8
print("Parameters:",sum(f[k].size for k in f.files))
print("SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
with open("/work/validation_metrics.json","w") as fp:
    json.dump({"sequences":32,"passes":[2,3,4,5,6,7],"metrics":report},fp,indent=2)
