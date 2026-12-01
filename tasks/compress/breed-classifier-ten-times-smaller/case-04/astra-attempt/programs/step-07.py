# WHY: Compare padding-aware and stationary tensor factorizations under the same
# finite-grid weight-operator metric. This evaluates no network inputs or outputs.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import json, numpy as np
base=open('/work/build_coherent.py').read()
extra=r'''
def gridmetric(p,q,ell,h,n,stride):
    t=stride*np.arange(n)
    vy=((t[None,:]+p[:,0,None]>=0)&(t[None,:]+p[:,0,None]<h)).astype(float)
    vx=((t[None,:]+p[:,1,None]>=0)&(t[None,:]+p[:,1,None]<h)).astype(float)
    uy=((t[None,:]+q[:,0,None]>=0)&(t[None,:]+q[:,0,None]<h)).astype(float)
    ux=((t[None,:]+q[:,1,None]>=0)&(t[None,:]+q[:,1,None]<h)).astype(float)
    return metric(p,q,ell)*(vy@uy.T/n)*(vx@ux.T/n)

GRIDS={1:(64,32,2),2:(32,16,2),3:(16,16,1),4:(8,8,1),5:(8,8,1),6:(8,8,1)}

def tensor_cross(a,b,C,R,importance):
    return np.einsum('ois,ij,st,ojt,o->',a,C,R,b,importance,optimize=True)
'''
base=base.replace("def project(w,p,ell,h,n,stride):",extra+"\ndef project(w,p,ell,h,n,stride):")
insertion=r'''
    # Common finite-grid coefficient error for the two predetermined designs.
    Hfull=np.einsum('oi,ijs->ojs',A,approx[ids],optimize=True)
    Rss=gridmetric(p,p,ell,h,n,stride)
    Rtt=gridmetric(TP,TP,ell,h,n,stride)
    Rst=gridmetric(p,TP,ell,h,n,stride)
    srcnorm=tensor_cross(E,E,Cstudent,Rss,imp[l])
    crossnorm=tensor_cross(E,Hfull,Cstudent,Rst,imp[l])
    appnorm=tensor_cross(Hfull,Hfull,Cstudent,Rtt,imp[l])
    op_error=float((srcnorm+appnorm-2*crossnorm)/srcnorm)
    LOG.setdefault('finite_operator_errors',[]).append(op_error)
    print('  finite-grid tensor error',op_error,flush=True)
'''
needle="    OUT[f'dw{k}_w']=D.reshape(len(D),1,3,3)"
assert needle in base
base=base.replace(needle,insertion+"\n"+needle)
for label,finite in [('coherent_stationary',False),('coherent_padded',True)]:
    code=base
    if finite:
        code=code.replace("R=metric(p,p,ell)\n    G=metric(TP,TP,ell)\n    cross=metric(p,TP,ell)",
                          "R=gridmetric(p,p,ell,h,n,stride)\n    G=gridmetric(TP,TP,ell,h,n,stride)\n    cross=gridmetric(p,TP,ell,h,n,stride)")
        code=code.replace("R=metric(POS[l],POS[l],ELL[l])",
                          "R=gridmetric(POS[l],POS[l],ELL[l],*GRIDS[l])")
        code=code.replace("Rp=metric(POS[l],POS[l],ELL[l])",
                          "Rp=gridmetric(POS[l],POS[l],ELL[l],*GRIDS[l])")
        code=code.replace("R=metric(p,p,ell)\n    Gsource=gram(w,Csource,R)",
                          "R=gridmetric(p,p,ell,h,n,stride)\n    Gsource=gram(w,Csource,R)")
    code=code.replace("'/work/coherent.npz'",f"'/work/{label}.npz'")
    code=code.replace("'/work/coherent_copy.npz'",f"'/work/{label}_copy.npz'")
    code=code.replace("'/work/coherent_log.json'",f"'/work/{label}_log.json'")
    open(f'/work/build_{label}.py','w').write(code)
    print('\nBUILD',label,flush=True)
    exec(compile(code,f'/work/build_{label}.py','exec'),{})
for label in ['coherent_stationary','coherent_padded']:
    a=json.load(open(f'/work/{label}_log.json'))
    print(label,'finite tensor errors',np.round(a['finite_operator_errors'],4),
          'sum',sum(a['finite_operator_errors']),
          'interpolation cost',sum(t['plain_error']+t['norm_excess']
                                   for t in a['interpolation_diagnostics']))
