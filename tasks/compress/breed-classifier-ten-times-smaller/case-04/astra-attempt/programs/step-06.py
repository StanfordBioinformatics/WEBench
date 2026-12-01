# WHY: Compare two channel interpolation designs using only filter reconstruction
# and triangle-inequality excess, which measures incoherent mixing of filters.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import numpy as np, json
base=open('/work/build_compression.py').read()
# Add diagnostics to the existing weight-only selector.
old="""err=float(np.sum(iw[:,None]*rem**2)/np.sum(iw[:,None]*data**2))
    return inds,A,err"""
new="""err=float(np.sum(iw[:,None]*rem**2)/np.sum(iw[:,None]*data**2))
    nrm=np.linalg.norm(F,axis=1)
    rex=F-A@F[inds]
    plain=float(np.sum(importance[:,None]*rex**2)/np.sum(importance[:,None]*F**2))
    excess=A@nrm[inds]-nrm
    excess_error=float(np.sum(importance*excess**2)/np.sum(importance*nrm**2))
    print('  interpolation diagnostics:', 'plain weight error',plain,
          'norm-excess error',excess_error,
          'center-ratio quantiles',np.round(np.quantile((A@m[inds])/m,[0,.25,.5,.75,1]),3),
          flush=True)
    LOG.setdefault('interpolation_diagnostics',[]).append(
        dict(n=len(F),r=r,plain_error=plain,norm_excess=excess_error))
    return inds,A,err"""
assert old in base
base=base.replace(old,new)
for label,strength in [('baseline',0.),('coherent',1.)]:
    code=base
    if strength:
        line="data=np.c_[F,.25*b]/m[:,None]"
        replacement=f"data=np.c_[F,.25*b,{strength}*np.linalg.norm(F,axis=1)]/m[:,None]"
        assert line in code
        code=code.replace(line,replacement)
    code=code.replace("'/work/answer.npz'",f"'/work/{label}.npz'")
    code=code.replace("'/work/direct_compression.npz'",f"'/work/{label}_copy.npz'")
    code=code.replace("'/work/compression_log.json'",f"'/work/{label}_log.json'")
    open(f'/work/build_{label}.py','w').write(code)
    print('\nBUILD',label,flush=True)
    exec(compile(code,f'/work/build_{label}.py','exec'),{})
for label in ['baseline','coherent']:
    a=json.load(open(f'/work/{label}_log.json'))
    criterion=sum(t['plain_error']+t['norm_excess'] for t in a['interpolation_diagnostics'])
    print(label,'sum of normalized weight and norm-excess errors',criterion)
