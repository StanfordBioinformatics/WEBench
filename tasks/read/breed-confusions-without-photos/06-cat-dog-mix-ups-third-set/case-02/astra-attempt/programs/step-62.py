# WHY: Record the selected preconstructed structural candidate, summarize measured controls, and verify that supplied weights remain unchanged.
import numpy as np
pairs=[(0,2),(1,3),(5,4),(6,7)]
for name,passes in [('3-D histogram controls',range(41,45)),
                    ('2-D histogram controls',[45,46])]:
    z=[]
    for p in passes:
        q=np.load(f'/work/pass_{p}.npz')
        z.append(q[q.files[0]])
    z=np.concatenate(z).reshape(-1,4,8)
    delta=z[:,:2].mean(1)-z[:,2:].mean(1)
    print(name)
    for a,b in pairs:
        d=delta[:,a]-delta[:,b]
        print((a,b),'mean cat-minus-dog contrast:',round(float(d.mean()),4),
              'positive conditions:',int((d>0).sum()),'/',len(d))
f=np.array([0,3,2,1,5,4,7,6],dtype=np.int64)
candidates=np.load('/work/structural_candidates.npy')
assert np.any(np.all(candidates==f,axis=1))
S=np.eye(8,dtype=np.float64)[f]
assert S.shape==(8,8) and np.isfinite(S).all()
original=np.load('/work/weights_copy.npz')
assert set(original.files)==set(W)
for k in W:
    assert np.array_equal(np.asarray(W[k]),original[k]), k
np.savez('/work/answer.npz',S=S)
print('Weights unchanged.')
print('Saved /work/answer.npz; row winners:',S.argmax(axis=1).tolist(),
      'dtype:',S.dtype,'shape:',S.shape)
