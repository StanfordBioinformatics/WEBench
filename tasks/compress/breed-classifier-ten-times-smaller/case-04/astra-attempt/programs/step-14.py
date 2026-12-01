# WHY: Optimize the verified coupled weight-tensor objective. No network behavior,
# images, labels, activations, EXECUTE results, or scores enter this optimization.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import numpy as np, json, time
from scipy.optimize import minimize
ns={}
exec(compile(open('/work/joint_refine.py').read(),'/work/joint_refine.py','exec'),ns)
start=time.time()
history=[];counter=[0]
def callback(theta):
    counter[0]+=1
    if counter[0]%50==0:
        val,grad,rec=ns['coefficient_objective'](theta,True)
        entry={'iteration':counter[0],'objective':val,'terms':rec,
               'seconds':time.time()-start}
        history.append(entry)
        np.save(f'/work/joint_theta_{counter[0]}.npy',theta)
        ns['write_network'](theta,f'/work/joint_{counter[0]}.npz')
        print('iteration',counter[0],'objective',val,
              'linear',round(sum(r['linear'] for r in rec),5),
              'quadratic',round(sum(r['quadratic'] for r in rec),5),
              'drift',np.round([r['drift'] for r in rec],4),
              'seconds',round(time.time()-start,1),flush=True)
res=minimize(ns['coefficient_objective'],ns['THETA0'],jac=True,method='L-BFGS-B',
             bounds=ns['bounds'],callback=callback,
             options={'maxiter':400,'maxcor':15,'ftol':1.e-11,'gtol':1.e-7,'maxls':30})
val,gr,rec=ns['coefficient_objective'](res.x,True)
np.save('/work/joint_theta_final.npy',res.x)
ns['write_network'](res.x,'/work/joint_refined.npz')
json.dump({'history':history,'final_objective':val,'final_terms':rec,
           'message':str(res.message),'iterations':int(res.nit)},
          open('/work/joint_optimization_log.json','w'),indent=2)
print('Finished:',res.message,'iterations',res.nit,'objective',val,
      'elapsed seconds',time.time()-start)
print('Final coefficient terms:',rec)
