# WHY: Compare saved EXECUTE results and audit the submitted weight update without running a network.
import numpy as np, hashlib
base=np.load('/work/measured.npz')
edited=np.concatenate([np.load('/work/pass_%d.npz'%i)['answer__outputs'] for i in [11,12,13]])
original=base['L']; breeds=base['breeds']
p0=original.argmax(1); p1=edited.argmax(1)
m=(breeds==15)&(p0==3)
print('eligible target success',int(np.sum(p1[m]==1)),'/',int(m.sum()))
for name,mask in [('close',(breeds>=12)&(breeds<15)),('unrelated',breeds<12)]:
    print(name,'retention',int(np.sum(p1[mask]==p0[mask])),'/',int(mask.sum()),
          'max logit change',float(np.max(abs(edited[mask]-original[mask]))))
print('all target predictions',p1[breeds==15])
a=np.load('/work/answer.npz')
U,V=a['U'],a['V']
D=U@V
print('keys',a.files,'shapes',U.shape,V.shape,'dtypes',U.dtype,V.dtype)
print('rank',np.linalg.matrix_rank(D),'changed rows',np.flatnonzero(np.any(D!=0,axis=1)))
print('finite',np.isfinite(U).all() and np.isfinite(V).all())
print('maximum magnitude',max(abs(U).max(),abs(V).max()))
print('sha256',hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
