# WHY: Summarize EXECUTE results and inspect the submission file; no network execution or fitting.
import numpy as np
from pathlib import Path
exec(Path('/work/summarize.py').read_text())
candidate=np.load('/work/answer.npz')
snapshot=np.load('/work/corrected_candidate.npz')
required={'V':(96,128),'d':(96,),'C':(12,96),'e':(12,)}
assert set(candidate.files)==set(required)
for key,shape in required.items():
    x=candidate[key]
    assert x.shape==shape and x.dtype==np.float64
    assert np.all(np.isfinite(x)) and np.max(np.abs(x))<=1e12
    assert np.array_equal(x,snapshot[key])
    print(key,'shape',x.shape,'dtype',x.dtype,'max magnitude',np.max(np.abs(x)))
z=np.load('/work/source_arrays.npz')
v=candidate['V'][-12:]; d=candidate['d'][-12:]
lower=np.maximum(v,0)@z['lo']+np.minimum(v,0)@z['hi']+d
print('Affine carrier lower bounds over the box:',lower)
print('Candidate unchanged since the weight-only orientation correction.')
