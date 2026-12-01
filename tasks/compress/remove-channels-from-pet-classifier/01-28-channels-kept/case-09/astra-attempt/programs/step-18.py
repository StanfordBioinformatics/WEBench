# WHY: Select the final weights by the fixed, penalized weight-tensor objective only, and write the required answer file.
import sys, numpy as np, time
sys.path.insert(0,'/work')
from affine_free import AffineFree
D=np.load('/work/tensor_source.npz'); M=np.load('/work/pool_metric.npz')
R=np.load('/work/path_metric.npz')['R']
obj=AffineFree(M['G'],M['B'],M['rh'],M['wh'],R@D['F'])
base=AffineFree(M['G'],M['B'],M['rh'],M['wh'],D['F'])
old=np.load('/work/free_solution.npz')
bestx=old['x'].copy(); bestloss=float(old['loss']); bestname='cluster_47_free'
for name in ['greedy','cluster_23','paired']:
    P0=np.load('/work/start_'+name+'.npz')['P']
    start=time.time()
    res=obj.optimize(P0,maxiter=1000)
    loss=obj.calc(res.x,False)[0]
    print(name,'penalized weight objective',loss,'iterations',res.nit,
          'seconds',time.time()-start,flush=True)
    np.savez('/work/free_'+name+'.npz',x=res.x,P=obj.getP(res.x)[0],loss=loss)
    if loss<bestloss:
        bestx=res.x.copy(); bestloss=loss; bestname=name+'_free'
P,C,fb=base.export(bestx,D['A'],D['b'],D['fb'],'/work/answer.npz')
penalty=obj.bias_penalty*np.sum(bestx[-28:]**2)
print('selected',bestname)
print('weighted tensor discrepancy fraction',(bestloss-penalty)/obj.total)
print('unweighted tensor discrepancy fraction',(base.calc(bestx,False)[0]-penalty)/base.total)
print('offset penalty',penalty)
np.savez('/work/final_design.npz',x=bestx,P=P,C=C,loss=bestloss,name=bestname)
with np.load('/work/answer.npz') as ans:
    for key in ans.files:
        arr=ans[key]
        print(key,arr.shape,arr.dtype,'all finite',np.isfinite(arr).all(),
              'max absolute entry',np.max(np.abs(arr)))
