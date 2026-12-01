# WHY: Analyze stored EXECUTE results and predeclared weight objectives; no fitting or network execution.
import numpy as np
p=np.load('/work/pass_2.npz')
X=np.load('/work/cal.npy')
mt,lt=p['source__mean'],p['source__logvar']
rt=np.sum((X-p['source__decoded'])**2,axis=1)
for name in ['robust_head','correlated_head','decoder_chain']:
    m,l=p[name+'__mean'],p[name+'__logvar']
    K=np.sum(np.expm1(lt-l)+(m-mt)**2*np.exp(-l)+l-lt,axis=1)/16
    r=np.sum((X-p[name+'__decoded'])**2,axis=1)
    print(name,'K',K,'mean',K.mean(),'relative deterministic reconstruction difference',(r-rt).sum()/rt.sum())
A=np.load('/work/source_arrays.npz')['W']
names=['baseline','input_metric','head_metric','robust_head','correlated_head','decoder_chain','polynomial_geometry']
metricfiles=['design_metrics','robust_head_metric','correlated_head_metric','decoder_chain_metric','polynomial_geometry_metric']
for mf in metricfiles:
    f=np.load('/work/'+mf+'.npz')
    C,G=f['C'],f['G']
    errors=[]
    for name in names:
        t=np.load('/work/'+name+'.npz')
        E=A-t['U']@t['V']
        errors.append(np.sqrt(max(0,np.einsum('ij,ij->',E,G@E@C))))
    print(mf,dict(zip(names,np.round(errors,6))))
