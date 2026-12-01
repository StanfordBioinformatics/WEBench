# WHY: Inspect final linear DC colour transfer and bias/norm displacements after the exposure-aware inverse and detail normalization, using only kernel coefficients.
import sys,numpy as np;sys.path.insert(0,'/work')
import metric as m,first as f,detail as d,spline as s,exposure as e
M=m.setup(W,False);c=e.build(W,M);wp,bp,g=d.finish1(c)
D0=m.d;D1=(wp.reshape(32,3,15).sum(axis=-1)*c['params'][0])@m.cmix
ix=[0,1,3,5,6,8,9,12,14,23,25,30,31]
print('ID, DC neutral difference, size of colour-difference part (ratios), DC difference norm in PSD metric')
print(np.round(np.c_[ix,(D1-D0).sum(axis=1)[ix],(np.linalg.norm(D1-D1.mean(axis=1)[:,None],axis=1)/np.linalg.norm(D0-D0.mean(axis=1)[:,None],axis=1))[ix],
                     (np.einsum('ic,cd,id->i',D1-D0,m.colour,D1-D0)**.5)[ix]],3))
