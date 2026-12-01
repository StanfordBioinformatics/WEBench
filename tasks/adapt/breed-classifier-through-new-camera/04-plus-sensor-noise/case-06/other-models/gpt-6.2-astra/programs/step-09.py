# WHY: Decompose the filter-metric losses with/without the curvature nuisance term and inspect signs of second-layer sensitivity to brightness-related filter banks.
import sys,numpy as np;sys.path.insert(0,'/work')
import metric as m,first as f
m.setup(W,False)
for nc in [0,.25,1]:
    c=f.build(W,.65,nc,False)
    k,a,nl,nv=c['params']; D1=c['wp'].reshape(32,3,15).sum(axis=-1); De=(D1*k)@m.cmix
    print('curvature covariance fraction',nc)
    ix=[0,1,5,8,9,23,24,25,31]
    print('iy, DC vector error, signed nonlinear norm:, residual metric-energy ratio')
    print(np.round(np.c_[ix,(De-m.d)[ix],(D1*nl).sum(axis=1)[ix],(c['ny']/c['n0'])[ix]],3))
print('intensity signs/alignment for filter DC projections')
print(np.c_[m.w.sum(axis=(1,2,3)),c['align']].T.round(2))
