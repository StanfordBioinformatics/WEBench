# WHY: Summarize EXECUTE measurements and verify submission weights and affine-carrier box bounds; no network is run or fitted.
import numpy as np, shutil, json
exec(open('/work/summarize.py').read())
base=np.load('/work/base.npz')
answer=np.load('/work/answer.npz')
assert set(answer.files)=={'V','d','C','e'}
for key,shape in {'V':(92,128),'d':(92,),'C':(12,92),'e':(12,)}.items():
    t=answer[key]
    assert t.shape==shape and t.dtype==np.float64
    assert np.array_equal(t,base[key])
    assert np.isfinite(t).all() and np.max(np.abs(t))<=1e12
    print(key,"shape",t.shape,"dtype",t.dtype,"max magnitude",float(np.max(np.abs(t))))
z=np.load('/work/source_arrays.npz')
R=answer['V'][81:]; d=answer['d'][81:]
lower=np.maximum(R,0)@z['lo']+np.minimum(R,0)@z['hi']+d
print("Affine-carrier global box lower bounds:",lower)
assert lower.min()>0.99999999
report=json.load(open('/work/measurement_report.json'))
print("FINAL SELECTED CANDIDATE:",json.dumps(report['base'],indent=2))
