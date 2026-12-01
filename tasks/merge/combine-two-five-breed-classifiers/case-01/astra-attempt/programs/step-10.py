# WHY: Freeze the candidate selected from weight-tensor measurements, without using behavioral comparisons.
import numpy as np
from pathlib import Path
import hashlib
source=Path('/work/path_rational_corrected.npz')
target=Path('/work/answer.npz')
target.write_bytes(source.read_bytes())
z=np.load(target)
expected={
    'c1_W':(16,3,3,5),'c1_b':(16,),
    'c2_W':(32,16,5,3),'c2_b':(32,),
    'c3_W':(64,32,3,3),'c3_b':(64,),
    'f1_W':(64,1024),'f1_b':(64,),
    'f2_W':(10,64),'f2_b':(10,)
}
assert set(z.files)==set(expected)
for key,shape in expected.items():
    assert z[key].shape==shape and z[key].dtype==np.float64
    assert np.isfinite(z[key]).all()
print('Frozen:',target)
print('SHA256:',hashlib.sha256(target.read_bytes()).hexdigest())
print('Source-head row sums:',np.linalg.norm(z['f2_W'][:5].sum(0)),
      np.linalg.norm(z['f2_W'][5:].sum(0)))
