# WHY: Obtain active-unit estimates for the output repair and isolate residual fc1 contrast offsets.
import numpy as np
np.set_printoptions(precision=4,linewidth=160,suppress=True)
exec(open('/work/geom.py').read())
FF=ren(F); u,s,_=np.linalg.svd(FF-FF.mean(0),full_matrices=False)
p=np.linalg.norm(A@u[:,:12],axis=1)
live=np.clip(np.maximum((p-.18)/.16,(np.abs(B).max(0)-.09)/.065),0,1)
print("weak units",np.where(live<.75),live.sum())
Y,H=geom(A,B)
k=live>.75; q=np.quantile(B[:,k],[.03,.1,.25,.4,.55,.7,.85,.93,.97],axis=1).T
print("active means",B[:,k].mean(1))
print("active unaffected minus donor",q[N].mean(0)-q[D])
print("active unaffected minus recip",q[N].mean(0)-q[[3,6]])
