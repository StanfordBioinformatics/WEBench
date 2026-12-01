# WHY: Build conservative class-weighted designs, optionally matching normalized
# outer products of filter rows. These are weight-tensor products, not activations.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import numpy as np, json
base=open('/work/build_task_weighted.py').read()
# Account for uncertainty in current-layer rectifier gates in the quadratic metric.
base=base.replace("imp={i:np.diag(HS[i]).copy() for i in HS}",
                  "HG={i:.5*HS[i]+.5*np.diag(np.diag(HS[i])) for i in HS}\nimp={i:np.diag(HS[i]).copy() for i in HS}")
base=base.replace("Hout=HS[1]","Hout=HG[1]").replace("Hout=HS[l]","Hout=HG[l]")
# Blend diagonal and filter-Gram row norms for both head contraction and its metric.
base=base.replace("ss=np.maximum(np.linalg.norm(vv,axis=1),1.e-8)",
"""Kh=feature_metric(GS[6],u_h)
ss=np.sqrt(np.maximum(.5*np.sum(vv*vv,axis=1)+
                      .5*np.einsum('oi,ij,oj->o',F1,Kh,F1),1.e-16))""")
base=base.replace("s=np.maximum(np.linalg.norm(V,axis=1),1.e-8)",
"""Kh=feature_metric(GS[6],u)
s=np.sqrt(np.maximum(.5*np.sum(V*V,axis=1)+
                     .5*np.einsum('oi,ij,oj->o',F1,Kh,F1),1.e-16))""")
qhelper=r'''
    def quad_terms(bb,AA):
        X=bb[:,:d]
        nx=np.sqrt(np.sum(X*X,axis=1)+1.e-16)
        nf=np.maximum(targetnorm,1.e-8)
        XB=X@X.T; XF=X@F.T
        Kb=XB**2/np.outer(nx,nx)
        cross=XF.T**2/np.outer(nf,nx)
        M=AA.T@(importance[:,None]*AA)
        N=AA.T*importance[None,:]
        val=np.sum(importance*nf*nf)-2*np.sum(importance[:,None]*AA*cross)+np.sum(M*Kb)
        ga=2*importance[:,None]*(AA@Kb-cross)
        S=((M*XB)/nx[None,:])@X-((N*XF)/nf[None,:])@F
        gb=4*S/nx[:,None]-2*(np.sum(S*X,axis=1)/nx**3)[:,None]*X
        return val,ga,gb
'''
base=base.replace("    def objective(x,AA):",qhelper+"\n    def objective(x,AA):")
base=base.replace("        return val,grad.ravel()",
"""        if BETA:
            qv,qa,qb=quad_terms(bb,AA)
            val+=BETA*qv
            grad[:,:d]+=BETA*qb
        return val,grad.ravel()""",1)
# The nonnegative interpolation update also gets the outer-product objective.
needle="            return val,grad.ravel()"
assert needle in base
base=base.replace(needle,
"""            if BETA:
                qv,qa,qb=quad_terms(B,aa)
                val+=BETA*qv
                grad+=BETA*qa
            return val,grad.ravel()""",1)
needle="    after=objective(B.ravel(),A)[0]"
base=base.replace(needle,needle+"""
    qv,_,_=quad_terms(B,A)
    qrel=float(qv/np.sum(importance*targetnorm**2))
    print('  outer-product coefficient error',qrel,flush=True)
    LOG.setdefault('outer_product_errors',[]).append(qrel)
""")
for label,beta in [('gated_plain',0.),('gated_quadratic',.5)]:
    code=base.replace("LOG={}","LOG={}\nBETA="+str(beta))
    code=code.replace("'/work/task_weighted.npz'",f"'/work/{label}.npz'")
    code=code.replace("'/work/task_weighted_copy.npz'",f"'/work/{label}_copy.npz'")
    code=code.replace("'/work/task_weighted_log.json'",f"'/work/{label}_log.json'")
    open(f'/work/build_{label}.py','w').write(code)
    print('\nBUILD',label,flush=True)
    exec(compile(code,f'/work/build_{label}.py','exec'),{})
for label in ['gated_plain','gated_quadratic']:
    a=json.load(open(f'/work/{label}_log.json'))
    comb=.5*sum(a['finite_operator_errors'])+.5*sum(a['class_weighted_tensor_errors'])
    print(label,'mixed linear tensor cost',comb,
          'outer-product cost',sum(a['outer_product_errors']),
          'channel weight/norm cost',
          sum(t['weight_error']+t['norm_error'] for t in a['refinement_diagnostics']))
