# WHY: Refine the candidate against full-support source coefficient tensors.
# Selection and optimization use only the stated weight-space objective.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import numpy as np, json, time
from scipy.optimize import minimize
ns={}
exec(compile(open('/work/joint_refine_full.py').read(),'/work/joint_refine_full.py','exec'),ns)
theta=np.load('/work/joint_theta_final.npy')
history=[];count=[0];start=time.time()
def callback(t):
    count[0]+=1
    if count[0]%50==0:
        val,g,rec=ns['coefficient_objective'](t,True)
        history.append({'iteration':count[0],'objective':val,'terms':rec,
                        'seconds':time.time()-start})
        np.save(f'/work/full_theta_{count[0]}.npy',t)
        ns['write_network'](t,f'/work/full_joint_{count[0]}.npz')
        print('iteration',count[0],'full-support objective',val,
              'linear',round(sum(r['linear'] for r in rec),5),
              'quadratic',round(sum(r['quadratic'] for r in rec),5),
              'drift',np.round([r['drift'] for r in rec],4),
              'seconds',round(time.time()-start,1),flush=True)
res=minimize(ns['coefficient_objective'],theta,jac=True,method='L-BFGS-B',
             bounds=ns['bounds'],callback=callback,
             options={'maxiter':400,'maxcor':15,'ftol':1.e-11,'gtol':1.e-7,'maxls':30})
val,g,rec=ns['coefficient_objective'](res.x,True)
np.save('/work/full_theta_final.npy',res.x)
ns['write_network'](res.x,'/work/full_joint_refined.npz')
json.dump({'history':history,'final_objective':val,'final_terms':rec,
           'message':str(res.message),'iterations':int(res.nit)},
          open('/work/full_joint_log.json','w'),indent=2)
print('Final full-support objective',val,'iterations',res.nit,'elapsed',time.time()-start)
print('Final terms:',rec)
