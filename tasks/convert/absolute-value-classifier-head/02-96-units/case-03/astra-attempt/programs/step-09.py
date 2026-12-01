# WHY: Measure errors from EXECUTE results only and save a reusable result-analysis script.
import numpy as np
r=np.load("/work/pass_2.npz"); N=2.6455384546558784
for name in ["candidate_box_v2","candidate_bias_v2"]:
    p=r[name+"__outputs"]; s=r["source__outputs"]
    e=np.sqrt(np.mean((p-s)**2,axis=1))
    print(name,"relative RMS",np.sqrt(np.mean(e**2))/N,"relative errors",e/N,
          "agreement",np.mean(p.argmax(1)==s.argmax(1)))
script=r'''
import numpy as np, glob
N=2.6455384546558784
def wilson(k,n):
    z=1.96; p=k/n; denom=1+z*z/n
    center=(p+z*z/(2*n))/denom
    radius=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/denom
    return center-radius,center+radius
for name in ["candidate_box_v2","candidate_bias_v2"]:
    errors=[]; matches=[]; counts=[]; min_hidden=None
    for file in sorted(glob.glob("/work/pass_*.npz"),key=lambda x:int(x.rsplit("_",1)[1].split(".")[0])):
        r=np.load(file)
        if name+"__outputs" not in r or "source__outputs" not in r: continue
        s=r["source__outputs"]; p=r[name+"__outputs"]
        errors.extend(np.mean((p-s)**2,axis=1))
        matches.extend(p.argmax(1)==s.argmax(1))
        counts.append(int(file.rsplit("_",1)[1].split(".")[0]))
        if "source__hidden" in r:
            v=r["source__hidden"].min(axis=0)
            min_hidden=v if min_hidden is None else np.minimum(min_hidden,v)
    if not errors: continue
    es=np.array(errors); n=len(es); matches=np.array(matches)
    tails=int(np.sum(np.sqrt(es)/N>.1))
    upper=np.sqrt(es.mean()+1.96*es.std(ddof=1)/np.sqrt(n))/N
    print(name,"passes",counts,"n",n,"relative RMS",np.sqrt(es.mean())/N,
          "95% RMS upper",upper,"max relative error",np.sqrt(es.max())/N,
          "agreement",int(matches.sum()),"/",n,"Wilson",wilson(int(matches.sum()),n),
          "tail",tails,"Wilson",wilson(tails,n))
    if min_hidden is not None:
        ids=np.load("/work/design_manifest.npz")["positive"]
        print("positive-bias source minima",dict(zip(ids.tolist(),min_hidden[ids].tolist())))
'''
open("/work/summarize.py","w").write(script)
