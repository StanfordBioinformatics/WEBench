# WHY: Summarize actual crop-test outputs and copy the unchanged Euclidean candidate into the submission file.
import numpy as np, shutil, hashlib
passes=[np.load('/work/pass_%d.npz'%i) for i in range(41,50)]
z0=np.concatenate([p['source__outputs'] for p in passes])
p0=z0.argmax(1)
preds=[]
for name in ['euclidean','channel','head']:
    z1=np.concatenate([p['candidate_%s__outputs'%name] for p in passes])
    p1=z1.argmax(1); preds.append(p1)
    eligible=(np.arange(36)<4)&(p0==3)
    print(name,"crop eligible target",np.sum(p1[eligible]==1),"/",eligible.sum(),
          "close retained",np.sum(p1[4:12]==p0[4:12]),"/8",
          "unrelated retained",np.sum(p1[12:]==p0[12:]),"/24")
assert all(np.array_equal(preds[0],p) for p in preds[1:])
shutil.copyfile('/work/candidate_euclidean.npz','/work/answer.npz')
a=np.load('/work/answer.npz')
assert set(a.files)=={'U','V'}
assert a['U'].shape==(128,1) and a['V'].shape==(1,129)
assert all(a[k].dtype==np.float64 and np.isfinite(a[k]).all()
           and np.abs(a[k]).max()<=1e6 for k in a.files)
print("Changed-row support:",np.flatnonzero(a['U'][:,0]))
print("Maximum factor magnitudes:",np.abs(a['U']).max(),np.abs(a['V']).max())
print("SHA256:",hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
