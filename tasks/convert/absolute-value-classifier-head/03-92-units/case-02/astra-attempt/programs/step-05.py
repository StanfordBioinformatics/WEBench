# WHY: Construct four predetermined, weight-derived conversions without evaluating any network.
import numpy as np, json
from pathlib import Path
z=np.load('/work/source_arrays.npz')
M,b,A,c=[z[k] for k in ['src_W','src_b','src_A','src_c']]
lo,hi=z['box_lo'],z['box_hi']
T=np.column_stack([M,b])
norms=np.linalg.norm(T,axis=1)
U=T/norms[:,None]
G=U@U.T
pairs=[]; cancels=[]; used=set()
for i in range(128):
    for j in range(i+1,128):
        if abs(G[i,j])>.998:
            assert i not in used and j not in used
            used.update([i,j])
            if G[i,j]>0 and A[:,i]@A[:,j]<0:
                cancels.append((i,j))
            else:
                pairs.append((i,j,1 if G[i,j]>0 else -1))
positive=[17,18,19,22,33,48,57,69,97,106,112,117]
designs={
    'A': dict(off=[13,116,90,44], keep=[]),
    'B': dict(off=[13,116,90,44,10], keep=[18]),
    'C': dict(off=[13,116,90,44,10,126], keep=[18,97]),
    'D': dict(off=[13,116,90,44,10,126,20,26], keep=[18,97,33,117]),
}
meta={'pairs':pairs,'cancellations':cancels,'designs':designs}
for name,design in designs.items():
    off=design['off']; on=[i for i in positive if i not in design['keep']]
    rows=[]; cols=[]
    for i,j,sgn in pairs:
        K=.5*(np.outer(A[:,i],T[i])+sgn*np.outer(A[:,j],T[j]))
        left,sv,right=np.linalg.svd(K,full_matrices=False)
        v=right[0].copy(); cc=left[:,0]*sv[0]
        if v@T[i]<0:
            v=-v; cc=-cc
        rows.append(v); cols.append(cc)
    omitted=used|set(off)|set(on)
    for i in range(128):
        if i not in omitted:
            rows.append(T[i].copy()); cols.append(.5*A[:,i])
    R=np.array(rows); C0=np.column_stack(cols)
    assert R.shape==(80,129), R.shape
    L=.5*A@M+.5*A[:,on]@M[on]-.5*A[:,off]@M[off]
    t=c+.5*A@b+.5*A[:,on]@b[on]-.5*A[:,off]@b[off]
    lower=np.maximum(L,0)@lo+np.minimum(L,0)@hi
    shift=1+np.maximum(-lower,0)
    V=np.vstack([R[:,:128],L])
    d=np.concatenate([R[:,128],shift])
    C=np.column_stack([C0,np.eye(12)])
    e=t-shift
    file=f'/work/candidate_{name}.npz'
    np.savez(file,V=V,d=d,C=C,e=e)
    print(name, "on:",on, "off:",off,
          "affine-unit lower bound:",np.min(lower+shift),
          "max weight:",max(np.max(np.abs(v)) for v in [V,d,C,e]))
Path('/work/designs.json').write_text(json.dumps(meta))
# Fix a random calibration order and input files before observing any execution.
order=np.random.default_rng(850127).permutation(512)
np.save('/work/test_order.npy',order)
X=z['calibration']
for k in range(3):
    np.save(f'/work/compare_source_{k}.npy',X[order[16*k:16*k+16]])
for k in range(12):
    np.save(f'/work/compare_{k}.npy',X[order[4*k:4*k+4]])
for k in range(35):
    np.save(f'/work/validate_{k}.npy',X[order[48+8*k:48+8*k+8]])
Path('/work/answer.npz').write_bytes(Path('/work/candidate_C.npz').read_bytes())
print("Built four candidates; C is the provisional answer. Input files contain 328 distinct calibration vectors.")
