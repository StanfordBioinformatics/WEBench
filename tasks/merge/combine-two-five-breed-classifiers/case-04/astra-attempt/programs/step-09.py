# WHY: Freeze the weight-objective-selected merge and verify its tensor schema before behavioral diagnostics.
import numpy as np, shutil, hashlib, json
src='/work/weight_merge_v5.npz'
dst='/work/answer.npz'
shutil.copyfile(src,dst)
expected={
 'c1_W':(16,3,3,5),'c1_b':(16,),
 'c2_W':(32,16,5,3),'c2_b':(32,),
 'c3_W':(64,32,3,3),'c3_b':(64,),
 'f1_W':(64,1024),'f1_b':(64,),
 'f2_W':(10,64),'f2_b':(10,)
}
z=np.load(dst)
assert set(z.files)==set(expected)
for key,shape in expected.items():
    a=z[key]
    assert a.shape==shape and a.dtype==np.float64 and np.isfinite(a).all()
    print(key, a.shape, str(a.dtype), 'norm', round(float(np.linalg.norm(a)),6))
digest=hashlib.sha256(open(dst,'rb').read()).hexdigest()
record={
 'selected':'weight_merge_v5.npz',
 'selection_basis':'weight-only tensor reconstruction plus filter-dispersion objective',
 'execute_passes_used_at_selection':0,
 'sha256':digest
}
open('/work/selection.json','w').write(json.dumps(record,indent=2))
print('SHA256',digest)
