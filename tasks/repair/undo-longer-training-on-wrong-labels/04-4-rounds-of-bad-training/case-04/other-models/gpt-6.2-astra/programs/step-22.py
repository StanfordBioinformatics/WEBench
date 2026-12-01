# WHY: Inspect structural conservation and possible overcorrection in the candidate's head matrices.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
exec(open('/work/design.py').read())
FF=ren(F); V,s,_=np.linalg.svd(FF-FF.mean(0),full_matrices=False)
for qa,qb in [(A,B),(A,l),(A+da,l)]:
    x=J@qb@qa
    xa=x-x.mean(1,keepdims=True)
    sq=xa@V[:,:11]
    print("path mean/norm/11-smooth norm; cosine of receipt to its donors and d5/d9")
    print(np.c_[x.mean(1),np.linalg.norm(xa,axis=1),np.linalg.norm(sq,axis=1)])
    cr=np.corrcoef(xa)
    print(cr[R,D],cr[5,9])
    print("fc1 sv",np.linalg.svd(qa,compute_uv=False)[:12])
    y,h=geom(qa,qb)
    print("B v top-affinity mean")
    print(np.array([w[q>-100].mean() if False else w[np.argsort(q)[-26:]].mean() for w,q in zip(qb,h)]))
print("A weight percentiles and row std stats orig vs proposed")
for ar in [A,A+da]:
 print(np.quantile(ar,[0,.01,.1,.9,.99,1]),np.quantile(ar.std(1),[0,.1,.5,.9,1]))
