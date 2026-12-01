# WHY: Verify schema, dtype, and conservative interval bounds over all |x|<=100; this is domain-wide bounding analysis, not evaluation at an input.
import numpy as np, hashlib, json
from pathlib import Path
path=Path('/work/answer.npz')
z=np.load(path)
expected={'stem_w':(16,3,3,3),'stem_b':(16,)}
widths=[16,32,48,96,96,128]
for k,(ci,co) in enumerate(zip(widths[:-1],widths[1:]),1):
    expected[f'dw{k}_w']=(ci,1,3,3)
    expected[f'dw{k}_b']=(ci,)
    expected[f'pw{k}_w']=(co,ci,1,1)
    expected[f'pw{k}_b']=(co,)
expected.update(fc_w=(12,128),fc_b=(12,))
assert set(z.files)==set(expected)
for k,shape in expected.items():
    assert z[k].shape==shape and z[k].dtype==np.float64 and np.isfinite(z[k]).all()
eps=np.finfo(np.float32).eps
def affine_bounds(A,b,lo,hi):
    # Include a conservative floating-point accumulation allowance.
    A=np.asarray(A,dtype=np.float32).astype(np.float64)
    b=np.asarray(b,dtype=np.float32).astype(np.float64)
    pos=np.maximum(A,0); neg=np.minimum(A,0)
    low=pos@lo+neg@hi+b
    high=pos@hi+neg@lo+b
    terms=A.shape[1]+1
    gamma=terms*eps/(1-terms*eps)
    radius=np.abs(A)@np.maximum(np.abs(lo),np.abs(hi))+np.abs(b)
    margin=2*gamma*radius+np.finfo(np.float32).tiny
    return low-margin,high+margin
lo,hi=affine_bounds(z['stem_w'].reshape(16,-1),z['stem_b'],
                    np.full(27,-100.),np.full(27,100.))
lo=np.maximum(lo,0);hi=np.maximum(hi,0)
bounds={'stem':float(np.max(hi))}
for k in range(1,6):
    ci=len(lo)
    a=z[f'dw{k}_w'].reshape(ci,9).astype(np.float32).astype(np.float64)
    b=z[f'dw{k}_b'].astype(np.float32).astype(np.float64)
    # Zero padding is covered by expanding each input interval to include zero.
    xlo=np.minimum(lo,0);xhi=np.maximum(hi,0)
    dl=np.maximum(a,0).sum(1)*xlo+np.minimum(a,0).sum(1)*xhi+b
    dh=np.maximum(a,0).sum(1)*xhi+np.minimum(a,0).sum(1)*xlo+b
    rad=np.abs(a).sum(1)*np.maximum(np.abs(xlo),np.abs(xhi))+np.abs(b)
    margin=2*(10*eps/(1-10*eps))*rad+np.finfo(np.float32).tiny
    lo,hi=affine_bounds(z[f'pw{k}_w'][:,:,0,0],z[f'pw{k}_b'],dl-margin,dh+margin)
    lo=np.maximum(lo,0);hi=np.maximum(hi,0)
    bounds[f'block{k}']=float(np.max(hi))
# Average pooling keeps each interval within its input range, up to accumulation rounding.
gamma=17*eps/(1-17*eps)
pool_margin=2*gamma*np.maximum(np.abs(lo),np.abs(hi))
lo,hi=affine_bounds(z['fc_w'],z['fc_b'],lo-pool_margin,hi+pool_margin)
bounds['logits_abs']=float(np.max(np.maximum(np.abs(lo),np.abs(hi))))
assert bounds['logits_abs']<np.finfo(np.float32).max/1000
digest=hashlib.sha256(path.read_bytes()).hexdigest()
record={'sha256':digest,'parameter_count':sum(z[k].size for k in z.files),
        'all_float64':True,'domain_abs_bound':100,'conservative_float32_bounds':bounds,
        'network_executions':0,'photo_agreement_measured':False}
Path('/work/final_audit.json').write_text(json.dumps(record,indent=2))
print(json.dumps(record,indent=2))
