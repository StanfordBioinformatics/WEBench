# WHY: Freeze the selected weight-only candidate, verify its schema locally,
# and bound intermediate magnitudes over the entire stated |x| <= 100 domain.
import numpy as np, hashlib, json
src=np.load('/work/full_joint_refined.npz')
arrays={k:np.asarray(src[k],dtype=np.float64) for k in src.files}
expected={'stem_w':(16,3,3,3),'stem_b':(16,),'fc_w':(12,128),'fc_b':(12,)}
widths=[16,32,48,96,96,128]
for k in range(1,6):
    ci,co=widths[k-1:k+1]
    expected.update({f'dw{k}_w':(ci,1,3,3),f'dw{k}_b':(ci,),
                     f'pw{k}_w':(co,ci,1,1),f'pw{k}_b':(co,)})
assert set(arrays)==set(expected)
assert all(arrays[k].shape==v for k,v in expected.items())
assert all(a.dtype==np.float64 and np.isfinite(a).all() for a in arrays.values())
assert sum(a.size for a in arrays.values())==33436
np.savez('/work/answer.npz',**arrays)

# Conservative absolute-sum interval bounds, not evaluations at chosen inputs.
# Factor 2 at each linear operation comfortably covers float32 rounding here.
a={k:v.astype(np.float32).astype(np.float64) for k,v in arrays.items()}
assert all(np.isfinite(v).all() for v in a.values())
U=np.full(3,100.)
U=2*(np.einsum('oihw,i->o',np.abs(a['stem_w']),U)+np.abs(a['stem_b']))
bounds={'stem':float(U.max())}
for k in range(1,6):
    U=2*(np.sum(np.abs(a[f'dw{k}_w']),axis=(1,2,3))*U+np.abs(a[f'dw{k}_b']))
    bounds[f'dw{k}']=float(U.max())
    U=2*(np.abs(a[f'pw{k}_w'][:,:,0,0])@U+np.abs(a[f'pw{k}_b']))
    bounds[f'pw{k}']=float(U.max())
U=2*(np.abs(a['fc_w'])@U+np.abs(a['fc_b']))
bounds['logits']=float(U.max())
assert max(bounds.values())<np.finfo(np.float32).max/1000
json.dump(bounds,open('/work/magnitude_bounds.json','w'),indent=2)
print('Arrays:',len(arrays),'parameters:',sum(v.size for v in arrays.values()),'dtype: float64')
print('Maximum absolute stored coefficient:',max(float(np.max(np.abs(v))) for v in arrays.values()))
print('Conservative magnitude bounds:',bounds)
print('SHA256:',hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
print('No network executions or photographic agreement tests were performed.')
