# WHY: Summarize EXECUTE diagnostics and certify finite numerical bounds without running a network.
import numpy as np, json
from pathlib import Path
D=np.load('/work/answer.npz')
expected={'c1_W':(16,3,3,5),'c1_b':(16,),
          'c2_W':(32,16,5,3),'c2_b':(32,),
          'c3_W':(64,32,3,3),'c3_b':(64,),
          'f1_W':(64,1024),'f1_b':(64,),
          'f2_W':(10,64),'f2_b':(10,)}
assert set(D.files)==set(expected)
for k,shape in expected.items():
    assert D[k].shape==shape and D[k].dtype==np.float64 and np.isfinite(D[k]).all()

outputs=[]
for p in [3,4,5]:
    z=np.load(f'/work/pass_{p}.npz')
    print('Pass',p,'saved keys',z.files)
    keys=[k for k in z.files if 'answer' in k and 'output' in k]
    if len(keys)==1:
        outputs.append(np.asarray(z[keys[0]]).reshape(-1,10))
if len(outputs)==3:
    y=np.concatenate(outputs)
    print('Practice output shape:',y.shape,'all finite:',np.isfinite(y).all())
    print('Prediction counts by output index:',np.bincount(y.argmax(1),minlength=10))
    print('Maximum absolute observed logit:',float(np.max(np.abs(y))))

# Channelwise interval upper bounds: zero padding is contained in these intervals.
u=np.maximum(0,100*np.abs(D['c1_W']).sum((1,2,3))+D['c1_b'])
bounds={'c1':float(u.max())}
for l in ['c2','c3']:
    u=np.maximum(0,np.einsum('oihw,i->o',np.maximum(D[l+'_W'],0),u)+D[l+'_b'])
    bounds[l]=float(u.max())
u=np.maximum(0,np.maximum(D['f1_W'],0)@np.repeat(u,16)+D['f1_b'])
bounds['f1']=float(u.max())
logit_bound=np.abs(D['f2_W'])@u+np.abs(D['f2_b'])
bounds['logits_absolute']=float(logit_bound.max())
print('Conservative full-domain bounds:',bounds)
Path('/work/numerical_bounds.json').write_text(json.dumps(bounds))
print('All submission tensors have the required shapes and float64 dtype.')
