# WHY: Summarize saved EXECUTE comparisons and quantify uncertainty, without evaluating a network or fitting weights.
import numpy as np, json
N=2.4444730404703066
src=[np.load("/work/pass_1.npz")["source__outputs"]]
pred=[np.load("/work/pass_2.npz")["tensor_opt_r12__outputs"]]
for p in range(7,39):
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
tail=int(np.sum(np.sqrt(err2)/N>.1))
stats={"n":n,"relative_rms":float(np.sqrt(err2.mean())/N),
       "relative_rms_95_upper":float(np.sqrt(err2.mean()+1.96*err2.std(ddof=1)/np.sqrt(n))/N),
       "agreements":int(matches.sum()),"agreement_Wilson95":wilson(int(matches.sum()),n),
       "tail_count":tail,"tail_Wilson95":wilson(tail,n),
       "maximum_relative_error":float(np.sqrt(err2.max())/N)}
print(stats)
for i in np.flatnonzero(~matches):
    a=int(src[i].argmax()); b=int(pred[i].argmax())
    print("disagreement index",i,"source class",a,"candidate class",b,
          "source margin",float(src[i,a]-src[i,b]),
          "relative RMS",float(np.sqrt(err2[i])/N))
np.savez("/work/validation_272_outputs.npz",source=src,candidate=pred)
with open("/work/validation_272_summary.json","w") as f: json.dump(stats,f,indent=2)
