# WHY: Summarize cached EXECUTE results only, and verify the locked candidate.
from pathlib import Path
script = r'''
import numpy as np, glob, hashlib, json
files=sorted(glob.glob("/work/pass_*.npz"),key=lambda f:int(f.rsplit("_",1)[1][:-4]))
ys=[]; yh=[]; hs=[]; ht=[]
for f in files:
    r=np.load(f)
    key="keep123" if "keep123__outputs" in r else "answer"
    ys.append(r["source__outputs"])
    yh.append(r[key+"__outputs"])
    hs.append(r["source__hidden"])
    ht.append(r[key+"__hidden"])
y=np.concatenate(ys); pred=np.concatenate(yh)
h=np.concatenate(hs); th=np.concatenate(ht)
N=2.6455384546558784
err=np.sqrt(np.mean((pred-y)**2,axis=1))
n=len(err); sq=err**2
rms=np.sqrt(sq.mean())/N
upper=np.sqrt(sq.mean()+1.96*sq.std(ddof=1)/np.sqrt(n))/N
agree=int(np.sum(np.argmax(y,axis=1)==np.argmax(pred,axis=1)))
tail=int(np.sum(err/N>.1))
def wilson(k,n):
    z=1.96;p=k/n
    center=(p+z*z/(2*n))/(1+z*z/n)
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [center-half,center+half]
s=np.load("/work/structure.npz")
print("passes",len(files),"vectors",n)
print("relative RMS",rms,"95% upper",upper)
print("relative error quantiles",np.quantile(err/N,[0,.5,.9,.95,.99,1]))
print("class agreements",agree,"/",n,"Wilson",wilson(agree,n))
print("tail count",tail,"Wilson",wilson(tail,n))
print("affine carrier minimum",th[:,80:].min())
for i in s["positive"]:
    print("source positive carrier",i,"range",float(h[:,i].min()),float(h[:,i].max()),"nonpositive",int(np.sum(h[:,i]<=0)))
for i in s["negative"]:
    print("source near-inactive unit",i,"range",float(h[:,i].min()),float(h[:,i].max()),"positive",int(np.sum(h[:,i]>0)))
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert digest==open("/work/locked_answer_sha256.txt").read()
print("Locked file hash verified.")
report={"passes":len(files),"n":n,"relative_rms":rms,"relative_rms_upper":upper,
        "agreements":agree,"agreement_wilson":wilson(agree,n),
        "tail_count":tail,"tail_wilson":wilson(tail,n),"max_relative_error":float(err.max()/N)}
with open("/work/validation_report.json","w") as f:json.dump(report,f,indent=2)
'''
Path("/work/summarize_validation.py").write_text(script)
exec(compile(script,"/work/summarize_validation.py","exec"))
