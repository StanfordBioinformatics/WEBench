# WHY: Summarize saved EXECUTE results for the four unchanged candidates, without fitting.
import numpy as np, json
from scipy.special import logsumexp, softmax
def load(p):
    z=np.load("/work/pass_%d.npz"%p)
    return np.asarray(z[z.files[0]],dtype=np.float64)
t=np.concatenate([load(p) for p in [1,16,17,18,19]])
tp=t.argmax(axis=1)
pt=softmax(t,axis=1)
tc=t-t.mean(axis=1,keepdims=True)
paths={
"00_raw_svd":[2,20,21,22,23],
"05_medium_spatial":[7,24,25,26,27],
"11_broad_norm_preserved":[13,28,29,30,31],
"13_broad_original_bias":[15,32,33,34,35]
}
summary=[]
for name,passes in paths.items():
    y=np.concatenate([load(p) for p in passes])
    agree=(y.argmax(axis=1)==tp)
    kl=np.mean(np.sum(pt*(t-logsumexp(t,axis=1,keepdims=True)-y+logsumexp(y,axis=1,keepdims=True)),axis=1))
    nll=np.mean(logsumexp(y,axis=1)-y[np.arange(len(t)),tp])
    rmse=np.sqrt(np.mean((y-y.mean(axis=1,keepdims=True)-tc)**2))
    row=dict(name=name,matches=int(agree.sum()),n=80,KL=float(kl),NLL=float(nll),RMSE=float(rmse))
    summary.append(row)
    print(row)
    print("disagreements",np.flatnonzero(~agree).tolist())
with open("/work/comparison_80.json","w") as f: json.dump(summary,f,indent=2)
np.savez("/work/comparison_80_logits.npz",source=t,
         **{name:np.concatenate([load(p) for p in ps]) for name,ps in paths.items()})
