# WHY: Summarize saved EXECUTE results and prepare input files for comparing an unchanged, prebuilt candidate.
import numpy as np, json
N=2.6455384546558784
ys=[]; ps=[]
for p in range(1,13):
    z=np.load(f"/work/pass_{p}.npz")
    ys.append(z["source__outputs"])
    ps.append(z["candidate_C__outputs"] if p<=4 else z["answer__outputs"])
y=np.vstack(ys); pred=np.vstack(ps)
sq=np.mean((pred-y)**2,axis=1)
print("C samples",len(sq),"relative RMS",np.sqrt(sq.mean())/N,
      "95% RMS upper",np.sqrt(sq.mean()+1.96*sq.std(ddof=1)/np.sqrt(len(sq)))/N,
      "disagreements",np.sum(pred.argmax(1)!=y.argmax(1)),
      "tail count",np.sum(np.sqrt(sq)/N>0.1),"max relative error",np.sqrt(sq.max())/N)
print("relative error quantiles",np.quantile(np.sqrt(sq)/N,[0,.5,.9,.95,.99,1]))
for j in range(4):
    x=np.vstack([np.load(f"/work/validate_{2*j:02d}.npy"),
                 np.load(f"/work/validate_{2*j+1:02d}.npy")])
    np.save(f"/work/recompare_D_{j:02d}.npy",x)
