# WHY: Freeze the selected weight-only design and audit its submission schema and numerical contents.
import numpy as np,shutil,hashlib
shutil.copyfile('/work/fold_oriented.npz','/work/answer.npz')
D=np.load('/work/answer.npz')
expected={
'c1_W':(48,3,5,7),'c1_b':(48,),
'c2_W':(48,48,3,3),'c2_b':(48,),
'c3_W':(128,48,1,7),'c3_b':(128,),
'c4_W':(128,1,7,1),'c4_b':(128,),
'c5_W':(128,128,3,3),'c5_b':(128,),
'att_v':(128,),'fc_W':(64,128),'fc_b':(64,),
'head_W':(12,64),'head_b':(12,)}
assert set(D.files)==set(expected)
for k,shape in expected.items():
    assert D[k].shape==shape and D[k].dtype==np.float64
    assert np.isfinite(D[k]).all()
print("schema audit passed; parameter count",sum(D[k].size for k in D.files))
print("largest absolute weight",max(float(np.max(np.abs(D[k]))) for k in D.files))
print("head group column-sum residuals",np.max(np.abs(D['head_W'][:6].sum(0))),
      np.max(np.abs(D['head_W'][6:].sum(0))))
print("sha256",hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
