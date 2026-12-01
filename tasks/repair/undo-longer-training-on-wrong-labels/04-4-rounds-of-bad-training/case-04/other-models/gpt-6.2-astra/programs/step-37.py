# WHY: Compute a bounded weight-Gram refinement of the input-side profiles of the rank-six selective edit.
import numpy as np
from scipy.optimize import minimize
np.set_printoptions(precision=3,suppress=True,linewidth=180)
src=r'''
exec(open('/work/design2.py').read())
sc=np.array([.64,.41,.77,.70,.82,.70])
U=diag['ui'].T
base=sc[:,None]*(diag['vp']-1)
ff=ren(F);uc,sf,_=np.linalg.svd(ff-ff.mean(0),full_matrices=False)
basis=uc[:,:13].T*np.sqrt(128.)
ii=np.triu_indices(128,1)
def kern(f):
    f=ren(f-f.mean(0))
    return f@f.T
def vf(x):
    v=x[ii];return (v-v.mean())/v.std()
khat=.62*vf(kern(ff))+.38*vf(kern(W['conv6_w'].sum((2,3))))
def calc(t):
    return A-.62*diag['dc'][:,None]-.022*U@(base+t.reshape(6,-1)@basis)
def criterion(t):
    k=kern(calc(t).T)
    return 1-np.mean(vf(k)*khat)
def solve(reg):
    def obj(t):
        return criterion(t)+reg*np.sum(t**2)/6
    r=minimize(obj,np.zeros((6,13)).ravel(),method='L-BFGS-B',options={'maxiter':50})
    return r.x.reshape(6,13)
'''
open('/work/refine.py','w').write(src)
exec(src)
for reg in [.18,.55]:
 t=solve(reg)
 print(reg,'profile perturbation rms and prior rms')
 print(np.c_[np.linalg.norm(t,axis=1),base.std(1)])
 print('objective (kernel only) before/after',criterion(0*t),criterion(t))
 er=t@basis
 print('cosines of added part with prior donor dirs')
 print((std(er)@std(base).T/128))
 print('corr with other frozen view, before/after')
 f5=W['conv6_w'].sum((2,3))@W['conv5_w'].sum((2,3))
 print([np.mean(vf(kern(calc(u).T))*vf(kern(f5))) for u in [0*t,t]])
