# WHY: Summarize fixed-candidate validation with sequence-level delta-method intervals.
import numpy as np, hashlib, json
p1=np.load("/work/pass_1.npz")
p2=np.load("/work/pass_2.npz")
p3=np.load("/work/pass_3.npz")
p4=np.load("/work/pass_4.npz")
yh=np.concatenate([p1["answer__outputs"],p4["answer__outputs"]])
report={}
for p,extra,sl in [("A",p2,slice(0,4)),("B",p3,slice(4,8))]:
    y=np.concatenate([p1[p+"__outputs"],extra[p+"__outputs"]])
    for label,ts in [("E",slice(None)),("F",slice(192,None))]:
        a=y[:,ts]; b=yh[:,ts,sl]
        num=np.sum((a-b)**2,axis=(1,2))
        den=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(num))/den.mean()
        report[label+"_"+p]={"NRMSE":float(np.sqrt(ratio)),
                             "upper95":float(np.sqrt(ratio+1.96*se))}
print("21-sequence validation:\n",json.dumps(report,indent=2))
print("All outputs finite:",np.isfinite(yh).all())
sha=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
print("Candidate unchanged:",sha=="77454c0c539ff521d54cd2043e77cfcbe73bf29b054463b717bed02683233ffe")
with open("/work/validation.json","w") as f:
    json.dump({"sequences":21,"passes":[1,2,3,4],"metrics":report,"sha256":sha},f,indent=2)
