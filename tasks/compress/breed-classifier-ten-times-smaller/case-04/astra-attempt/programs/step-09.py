# WHY: Form downstream quadratic metrics from source weight products, then compare
# ordinary and class-weighted tensor decompositions. All optimization targets are weights.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import numpy as np, json
base=open('/work/build_refined_padded.py').read()
insert=r'''
# Class-sensitive quadratic forms, constructed exclusively from weight products.
u_h=np.sqrt(np.maximum(np.diag(GS[6]),EPS));u_h/=np.median(u_h)
vv=F1*u_h[None,:]
ss=np.maximum(np.linalg.norm(vv,axis=1),1.e-8)
tt=(vv.sum(axis=1)+Z['fc1_b']/float(np.median(MU[5])))/ss
gg=.5*(1.+tt/np.sqrt(1.+tt*tt))
hh=F2@(gg[:,None]*F1)
HS={6:hh.T@hh}
HS[6]+=.3*np.diag(np.diag(HS[6]))
HS[6]*=128/np.trace(HS[6])
for ll in range(6,1,-1):
    ww=full(ll).reshape(full(ll).shape[0],full(ll).shape[1],-1)
    rr=gridmetric(POS[ll],POS[ll],ELL[ll],*GRIDS[ll])
    ww=ww@chol(rr)
    ho=.5*HS[ll]+.5*np.diag(np.diag(HS[ll]))
    hs=np.einsum('ois,op,pjs->ij',ww,ho,ww,optimize=True)
    hs+=.03*np.diag(np.diag(hs))
    HS[ll-1]=hs*(len(hs)/np.trace(hs))

def tensor_cross_full(a,b,C,R,H):
    return np.einsum('ois,op,ij,st,pjt->',a,H,C,R,b,optimize=True)
'''
base=base.replace("OUT={}",insert+"\nOUT={}")
score=r'''
    hs=HS[l]
    ss=tensor_cross_full(E,E,Cstudent,Rss,hs)
    cr=tensor_cross_full(E,Hfull,Cstudent,Rst,hs)
    ap=tensor_cross_full(Hfull,Hfull,Cstudent,Rtt,hs)
    task_error=float((ss+ap-2*cr)/ss)
    LOG.setdefault('class_weighted_tensor_errors',[]).append(task_error)
    print('  downstream-weighted coefficient error',task_error,flush=True)
'''
needle="    LOG.setdefault('finite_operator_errors',[]).append(op_error)"
base=base.replace(needle,needle+"\n"+score)
for label,weighted in [('refined_common_metric',False),('task_weighted',True)]:
    code=base
    if weighted:
        code=code.replace("OUT={}", "imp={i:np.diag(HS[i]).copy() for i in HS}\nOUT={}")
        code=code.replace("def sep_factor(w,C,G,importance,steps=35):",
                          "def sep_factor(w,C,G,importance,steps=45,Hout=None):")
        code=code.replace("sw=np.sqrt(imp)", """sw=np.sqrt(imp)
    Hout=np.diag(imp) if Hout is None else Hout
    LH=chol(Hout).T""")
        code=code.replace("u,s,v=np.linalg.svd(E[:,i,:]*sw[:,None],full_matrices=False)",
                          "u,s,v=np.linalg.svd(LH@E[:,i,:],full_matrices=False)")
        code=code.replace("P[:,i]=u[:,0]*s[0]/sw",
                          "P[:,i]=np.linalg.solve(LH,u[:,0]*s[0])")
        code=code.replace("den=np.einsum('oik,ij,ojk,o->',E,C,E,imp,optimize=True)",
                          "den=np.einsum('oik,op,ij,pjk->',E,Hout,C,E,optimize=True)")
        code=code.replace("H=(P.T@(imp[:,None]*P))*C", "H=(P.T@Hout@P)*C")
        code=code.replace("rhs=np.einsum('oi,o,ojk,ij->ik',P,imp,E,C,optimize=True)",
                          "rhs=np.einsum('io,ojk,ij->ik',P.T@Hout,E,C,optimize=True)")
        code=code.replace("np.einsum('oik,ij,ojk,o->',r,C,r,imp,optimize=True)/den",
                          "np.einsum('oik,op,ij,pjk->',r,Hout,C,r,optimize=True)/den")
        code=code.replace("P,D,losses=sep_factor(proj,Cstudent,G,imp[l])",
                          "P,D,losses=sep_factor(proj,Cstudent,G,imp[l],Hout=HS[l])")
        code=code.replace("def refine_channels(F,b,m,importance,r):",
                          "def refine_channels(F,b,m,importance,r,Hout=None):")
        code=code.replace("importance=importance/np.mean(importance)\n    from scipy.optimize import minimize",
                          """importance=importance/np.mean(importance)
    Hout=np.diag(importance) if Hout is None else Hout
    from scipy.optimize import minimize""")
        code=code.replace("val=np.sum(importance[:,None]*residual**2)+np.sum(importance*nr**2)",
                          "val=np.sum(residual*(Hout@residual))+np.sum(importance*nr**2)")
        code=code.replace("grad=2*AA.T@(importance[:,None]*residual)",
                          "grad=2*AA.T@Hout@residual")
        line="        for i in range(n): A[i]=nnls(left,right[i],maxiter=5000)[0]"
        repl=r'''
        def objective_a(x):
            aa=x.reshape(n,r)
            res=aa@B-target
            nr=aa@bn-targetnorm
            val=np.sum(res*(Hout@res))+np.sum(importance*nr**2)
            grad=2*Hout@res@B.T+2*(importance*nr)[:,None]*bn[None,:]
            return val,grad.ravel()
        opa=minimize(objective_a,A.ravel(),jac=True,method='L-BFGS-B',
                     bounds=[(0.,None)]*(n*r),
                     options={'maxiter':90,'ftol':1.e-11,'gtol':1.e-7,'maxcor':10})
        A=opa.x.reshape(n,r)
'''
        assert line in code
        code=code.replace(line,repl)
        line="    for i in range(n): A[i]=nnls(left,np.r_[target[i],targetnorm[i]],maxiter=5000)[0]"
        code=code.replace(line,"    # Keep the nonnegative class-weighted interpolation from the final alternating step.")
        code=code.replace("refine_channels(F,Z['conv1_b'],MU[1],imp[1],16)",
                          "refine_channels(F,Z['conv1_b'],MU[1],imp[1],16,Hout=HS[1])")
        code=code.replace("refine_channels(F,b,mout,imp[l],channels)",
                          "refine_channels(F,b,mout,imp[l],channels,Hout=HS[l])")
    code=code.replace("'/work/refined_padded.npz'",f"'/work/{label}.npz'")
    code=code.replace("'/work/refined_padded_copy.npz'",f"'/work/{label}_copy.npz'")
    code=code.replace("'/work/refined_padded_log.json'",f"'/work/{label}_log.json'")
    open(f'/work/build_{label}.py','w').write(code)
    print('\nBUILD',label,flush=True)
    exec(compile(code,f'/work/build_{label}.py','exec'),{})
for label in ['refined_common_metric','task_weighted']:
    a=json.load(open(f'/work/{label}_log.json'))
    print(label,'ordinary sum',sum(a['finite_operator_errors']),
          'downstream-weighted sum',sum(a['class_weighted_tensor_errors']))
