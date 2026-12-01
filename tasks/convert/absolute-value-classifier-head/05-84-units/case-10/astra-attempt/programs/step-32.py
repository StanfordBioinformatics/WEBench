# WHY: Compute diagnostics only from saved EXECUTE outputs, without changing or fitting any weights.
import numpy as np, json, hashlib
N=2.4444730404703066
src=[np.load("/work/pass_1.npz")["source__outputs"]]
pred=[np.load("/work/pass_2.npz")["tensor_opt_r12__outputs"]]
for p in range(7,23):
    a=np.load(f"/work/pass_{p}.npz")
    src.append(a["source__outputs"]); pred.append(a["answer__outputs"])
src=np.concatenate(src); pred=np.concatenate(pred)
err2=np.mean((pred-src)**2,axis=1); n=len(err2)
matches=src.argmax(axis=1)==pred.argmax(axis=1)
def wilson(k,n):
    z=1.96; p=k/n; den=1+z*z/n
    c=(p+z*z/(2*n))/den
    h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(c-h),float(c+h)]
stats={"n":n,"relative_rms":float(np.sqrt(err2.mean())/N),
       "relative_rms_95_upper":float(np.sqrt(err2.mean()+1.96*err2.std(ddof=1)/np.sqrt(n))/N),
       "agreements":int(matches.sum()),"agreement_Wilson95":wilson(int(matches.sum()),n),
       "tail_count":int(np.sum(np.sqrt(err2)/N>.1)),
       "maximum_relative_error":float(np.sqrt(err2.max())/N)}
print(stats)
print("answer sha256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
with open("/work/validation_144_summary.json","w") as f: json.dump(stats,f,indent=2)
