# WHY: Compare saved EXECUTE outputs only, and validate the submitted factors.
import numpy as np, hashlib
D=np.load('/work/measured.npz')
old=D['L'].argmax(1)
new_logits=np.concatenate([np.load('/work/pass_%d.npz'%p)['answer__outputs'] for p in (25,26,27)])
new=new_logits.argmax(1)
eligible=np.arange(4)[old[:4]==3]
print('target success:',int(np.sum(new[eligible]==2)),'/',len(eligible))
print('close retention:',int(np.sum(new[4:12]==old[4:12])),'/ 8')
print('unrelated retention:',int(np.sum(new[12:]==old[12:])),'/ 24')
for b in range(16):
    ix=np.flatnonzero(D['breeds']==b)
    print('breed',b,'source',old[ix].tolist(),'edited',new[ix].tolist())
with np.load('/work/answer.npz') as z:
    assert set(z.files)=={'U','V'}
    for k,shape in [('U',(128,4)),('V',(4,129))]:
        assert z[k].shape==shape and z[k].dtype==np.float64
        assert np.isfinite(z[k]).all() and np.abs(z[k]).max()<=1e6
print('sha256',hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
