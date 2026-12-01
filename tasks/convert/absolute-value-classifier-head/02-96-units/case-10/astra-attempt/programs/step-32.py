# WHY: Analyze saved EXECUTE results only; compute error/confidence summaries without running a network.
import numpy as np, json, hashlib
N=2.4444730404703066
S=[]; Y=[]; passes=[]
for p in range(1,26):
    z=np.load(f"/work/pass_{p}.npz")
    key="retain_pair__outputs" if p<=4 else "answer__outputs"
    if key not in z.files:
        continue
    S.append(z["source__outputs"]); Y.append(z[key]); passes.append(p)
S=np.concatenate(S); Y=np.concatenate(Y)
e2=np.mean((Y-S)**2,axis=1); n=len(e2)
agree=Y.argmax(1)==S.argmax(1)
tail=e2>(.1*N)**2
def wilson(k,n):
    z=1.96; ph=k/n; den=1+z*z/n
    center=(ph+z*z/(2*n))/den
    rad=z*np.sqrt(ph*(1-ph)/n+z*z/(4*n*n))/den
    return [float(center-rad),float(center+rad)]
out={"n":n,"relative_rms":float(np.sqrt(e2.mean())/N),
     "relative_rms_95_upper":float(np.sqrt(e2.mean()+1.96*e2.std(ddof=1)/np.sqrt(n))/N),
     "relative_max":float(np.sqrt(e2.max())/N),
     "class_disagreements":int((~agree).sum()),"agreement_Wilson95":wilson(int(agree.sum()),n),
     "tail_count":int(tail.sum()),"tail_Wilson95":wilson(int(tail.sum()),n),"passes":passes}
print(json.dumps(out,indent=2))
print("answer_sha256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
with open("/work/validation_summary.json","w") as f: json.dump(out,f,indent=2)
