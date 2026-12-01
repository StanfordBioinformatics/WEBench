# WHY: Summarize outputs and preactivations returned by EXECUTE; this does not run a network or change weights.
import numpy as np
runs=[np.load(f'/work/pass_{k}.npz') for k in range(1,26)]
y=np.concatenate([p['source__outputs'] for p in runs])
yh=np.concatenate([p['answer__outputs'] for p in runs])
H=np.concatenate([p['source__hidden'] for p in runs])
err2=np.mean((yh-y)**2,axis=1); N=2.821890796522425
print("Vectors:",len(y))
print("Relative RMS:",np.sqrt(err2.mean())/N)
print("Relative RMS 95% upper statistic:",np.sqrt(err2.mean()+1.96*err2.std(ddof=1)/np.sqrt(len(y)))/N)
print("Class disagreements:",int(np.sum(y.argmax(1)!=yh.argmax(1))))
print("Tail count:",int(np.sum(np.sqrt(err2)/N>0.1)))
print("Maximum relative per-vector RMS:",np.sqrt(err2.max())/N)
ds=np.load('/work/design_stats.npz')
print("Inactive-unit positive preactivations:",int(np.sum(H[:,ds['dead']]>0)))
print("Affine-approximated-unit negative preactivations:",int(np.sum(H[:,ds['active']]<0)))
