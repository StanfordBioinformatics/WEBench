# WHY: Validate the saved artifact after reopening it and perform an input-domain magnitude bound, not a network evaluation.
import numpy as np, os
z=np.load('/work/answer.npz')
old=np.load('/work/answer_before_global_alignment.npz')
expected={
'c1_w':(16,3,3,3),'c1_b':(16,),
'c2_w':(32,16,3,3),'c2_b':(32,),
'c3_w':(48,32,3,3),'c3_b':(48,),
'c4_w':(16,48,1,1),'c4_b':(16,),
'f1_w':(48,1024),'f1_b':(48,),
'f2_w':(10,48),'f2_b':(10,)}
assert set(z.files)==set(expected)
for k,shape in expected.items():
    v=z[k]
    assert v.shape==shape and v.dtype==np.float64 and np.isfinite(v).all()
    print(k,v.shape,'norm',float(np.linalg.norm(v)),'max abs',float(np.max(np.abs(v))))
print('Parameter count',sum(z[k].size for k in z.files))
print('Relative final output-weight correction',
      np.linalg.norm(z['f2_w']-old['f2_w'])/np.linalg.norm(old['f2_w']))
g=np.load('/work/global_alignment_summary.npz')
print('Weight-metric traces',np.trace(g['latent_gram']),np.trace(g['head_gram']))
bound=np.full(3,100.,dtype=np.float64)
for layer in range(1,5):
    w=z[f'c{layer}_w']; b=z[f'c{layer}_b']
    bound=np.abs(w).sum((2,3))@bound+np.abs(b)
    print('Domain absolute bound c'+str(layer),float(bound.max()))
bound=np.abs(z['f1_w'])@np.repeat(bound,64)+np.abs(z['f1_b'])
print('Domain absolute bound f1',float(bound.max()))
bound=np.abs(z['f2_w'])@bound+np.abs(z['f2_b'])
print('Domain absolute bound logits',float(bound.max()))
assert bound.max()<np.finfo(np.float32).max/1e6
for layer,n in [('c3',24),('c4',8),('f1',24)]:
    print(layer,'pair weight residual',np.max(np.abs(z[layer+'_w'][:n]+z[layer+'_w'][n:])),
          'pair bias residual',np.max(np.abs(z[layer+'_b'][:n]+z[layer+'_b'][n:])))
print('Artifact size',os.path.getsize('/work/answer.npz'))
