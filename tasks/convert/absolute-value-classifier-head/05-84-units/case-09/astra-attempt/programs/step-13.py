# WHY: Summarize EXECUTE-returned outputs and prepare input files; no network is evaluated or fitted.
import numpy as np, hashlib
fs=[]; gs=[]
for i in range(1,9):
    p=np.load(f'/work/pass_{i}.npz')
    fs.append(p['source__outputs']);gs.append(p['answer__outputs'])
f=np.concatenate(fs);g=np.concatenate(gs)
q=np.mean((f-g)**2,axis=1); err=np.sqrt(q); N=2.407997738145731
print("n:",len(q))
print("Relative RMS:",np.sqrt(q.mean())/N)
print("Relative RMS 95% upper:",np.sqrt(q.mean()+1.96*q.std(ddof=1)/np.sqrt(len(q)))/N)
print("Error quantiles:",np.quantile(err,[0,.5,.9,.95,.99,1]))
print("Class disagreements:",np.sum(f.argmax(1)!=g.argmax(1)))
print("Tail count:",np.sum(err/N>.1))
print("Candidate SHA256:",hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
z=np.load('/work/source_arrays.npz')
for k in range(32,50):
    np.save(f'/work/cal_{k:02d}.npy',z['calibration'][8*k:8*k+8])
