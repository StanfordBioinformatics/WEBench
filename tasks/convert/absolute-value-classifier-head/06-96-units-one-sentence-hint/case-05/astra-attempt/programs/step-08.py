# WHY: Summarize saved EXECUTE outputs, select an already-built candidate without fitting,
# and prepare further inputs without running either network.
import numpy as np, shutil
from pathlib import Path
N=2.821890796522425
print("saved result keys",np.load('/work/pass_1.npz').files)
for name in ('candidate_r3','candidate_r4'):
    src=[]; tgt=[]
    for k in range(1,5):
        p=np.load(f'/work/pass_{k}.npz')
        src.append(p['source__outputs']); tgt.append(p[name+'__outputs'])
    src=np.concatenate(src); tgt=np.concatenate(tgt)
    err2=np.mean((tgt-src)**2,axis=1)
    print(name, "n",len(src),"relative RMS",np.sqrt(err2.mean())/N,
          "max relative vector error",np.sqrt(err2.max())/N,
          "class disagreements",np.sum(src.argmax(1)!=tgt.argmax(1)),
          "tail count",np.sum(err2>(.1*N)**2))
shutil.copyfile('/work/candidate_r3.npz','/work/answer.npz')
z=np.load('/work/source_arrays.npz'); order=np.load('/work/evaluation_order.npy')
for k in range(46):
    ids=order[20+8*k:20+8*(k+1)]
    np.save(f'/work/validate_{k:02d}.npy',z['calibration'][ids])
print("answer.npz is an unchanged copy of candidate_r3.npz")
print("Prepared disjoint eight-vector validation batches.")
