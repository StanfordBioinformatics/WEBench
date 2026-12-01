# WHY: Compare already-recorded EXECUTE outputs and audit the submitted factors; no network evaluation or weight selection occurs.
import numpy as np, hashlib, json
s=np.load('/work/source_all.npz')
edited=np.concatenate([np.load(f'/work/pass_{i}.npz')['answer__outputs']
                       for i in range(25,48)])
assert edited.shape==s['o'].shape==(360,4)
p0=s['o'].argmax(axis=1)
p1=edited.argmax(axis=1)
breeds=s['breeds']
summary={}
for name,scope in [('original',np.arange(360)<36),('all_fixed_views',np.ones(360,dtype=bool))]:
    target=scope&(breeds==3)
    eligible=target&(p0==0)
    close=scope&(breeds<3)
    unrelated=scope&(breeds>3)
    counts={
        'eligible_target_success':[int(np.sum(eligible&(p1==2))),int(eligible.sum())],
        'all_target_destination':[int(np.sum(target&(p1==2))),int(target.sum())],
        'close_retention':[int(np.sum(close&(p1==p0))),int(close.sum())],
        'unrelated_retention':[int(np.sum(unrelated&(p1==p0))),int(unrelated.sum())]
    }
    summary[name]=counts
    print(name,counts)
print("Original-example changed predictions (index, breed, old, new):")
for i in np.flatnonzero((p0!=p1)&(np.arange(360)<36)):
    print(int(i),int(breeds[i]),int(p0[i]),int(p1[i]))
print("Changed fixed views per breed:")
for b in range(16):
    mask=breeds==b
    print(b,int(np.sum(mask&(p0!=p1))),"/",int(mask.sum()))
a=np.load('/work/answer.npz')
assert set(a.files)=={'U','V'}
U,V=a['U'],a['V']
assert U.shape==(128,2) and V.shape==(2,129)
assert U.dtype==np.float64 and V.dtype==np.float64
assert np.isfinite(U).all() and np.isfinite(V).all()
assert max(np.abs(U).max(),np.abs(V).max())<=1e6
print("Update rank:",np.linalg.matrix_rank(U@V))
print("Answer SHA256:",hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
print("These are reused photographs and correlated augmentations, not hidden-data confidence estimates.")
with open('/work/evaluation_summary.json','w') as f:
    json.dump(summary,f,indent=2)
