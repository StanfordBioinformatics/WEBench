# WHY: Check frozen-file integrity, summarize existing EXECUTE outputs, and bound all-domain magnitudes without evaluating an input.
import numpy as np, hashlib, json
path='/work/answer.npz'
record=json.load(open('/work/selection.json'))
assert hashlib.sha256(open(path,'rb').read()).hexdigest()==record['sha256']
z=np.load(path)
# Interval upper bounds: every input coordinate lies in [-100,100].
u=np.maximum(100*np.abs(z['c1_W']).sum((1,2,3))+z['c1_b'],0)
for layer in ['c2','c3']:
    u=np.maximum(np.einsum('oihw,i->o',np.maximum(z[layer+'_W'],0),u)+z[layer+'_b'],0)
u=np.maximum(np.maximum(z['f1_W'],0)@np.repeat(u,16)+z['f1_b'],0)
bound=np.abs(z['f2_W'])@u+np.abs(z['f2_b'])
assert np.isfinite(bound).all()
print('Conservative absolute-logit bound over the allowed domain:',float(bound.max()))
print('Answer SHA256 unchanged:',record['sha256'])
p=np.load('/work/pass_1.npz')
print('Saved diagnostic keys:',p.files)
for k in p.files:
    a=p[k]
    if np.issubdtype(a.dtype,np.number):
        print(k, a.shape, 'all finite:', bool(np.isfinite(a).all()))
