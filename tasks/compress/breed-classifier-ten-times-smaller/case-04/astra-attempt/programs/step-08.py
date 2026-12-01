# WHY: Refine channel bases by semi-nonnegative factorization of weight coefficients,
# biases, and weight-derived centering coefficients. No behavioral targets are used.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import numpy as np, json
base=open('/work/build_coherent_padded.py').read()
func=r'''
def refine_channels(F,b,m,importance,r):
    n,d=F.shape
    if r==n:
        return F.copy(),b.copy(),m.copy(),np.eye(n),0.,np.arange(n)
    ids,A,initial=select_channels(F,b,m,importance,r)
    target=np.c_[F,.25*b,m]
    B=target[ids].copy()
    targetnorm=np.linalg.norm(F,axis=1)
    importance=importance/np.mean(importance)
    from scipy.optimize import minimize
    def objective(x,AA):
        bb=x.reshape(r,d+2)
        bn=np.sqrt(np.sum(bb[:,:d]**2,axis=1)+1.e-16)
        residual=AA@bb-target
        nr=AA@bn-targetnorm
        val=np.sum(importance[:,None]*residual**2)+np.sum(importance*nr**2)
        grad=2*AA.T@(importance[:,None]*residual)
        grad[:,:d]+=2*((AA.T@(importance*nr))/bn)[:,None]*bb[:,:d]
        return val,grad.ravel()
    bounds=[(None,None)]*(r*(d+2))
    for j in range(r): bounds[j*(d+2)+d+1]=(.015,3.)
    before=objective(B.ravel(),A)[0]
    for it in range(12):
        bn=np.linalg.norm(B[:,:d],axis=1)
        left=np.c_[B,bn].T
        right=np.c_[target,targetnorm]
        for i in range(n): A[i]=nnls(left,right[i],maxiter=5000)[0]
        opt=minimize(objective,B.ravel(),args=(A,),jac=True,method='L-BFGS-B',
                     bounds=bounds,options={'maxiter':55,'ftol':1.e-11,'gtol':1.e-7,
                                           'maxcor':10})
        B=opt.x.reshape(r,d+2)
    bn=np.linalg.norm(B[:,:d],axis=1)
    left=np.c_[B,bn].T
    for i in range(n): A[i]=nnls(left,np.r_[target[i],targetnorm[i]],maxiter=5000)[0]
    after=objective(B.ravel(),A)[0]
    residual=F-A@B[:,:d]
    plain=float(np.sum(importance[:,None]*residual**2)/np.sum(importance[:,None]*F**2))
    ne=float(np.sum(importance*(A@bn-targetnorm)**2)/np.sum(importance*targetnorm**2))
    me=float(np.sum(importance*(A@B[:,-1]-m)**2)/np.sum(importance*m*m))
    print('  refined coefficient objective',before,'->',after,
          '; relative weight/norm/center errors',plain,ne,me,flush=True)
    LOG.setdefault('refinement_diagnostics',[]).append(
        dict(n=n,r=r,before=before,after=after,weight_error=plain,norm_error=ne,center_error=me))
    return B[:,:d],B[:,d]/.25,B[:,d+1],A,plain,ids
'''
base=base.replace("# Backwards weight-path importance.",func+"\n# Backwards weight-path importance.")
old="""ids,A,err=select_channels(F,Z['conv1_b'],MU[1],imp[1],16)
OUT['stem_w']=stem[ids]
OUT['stem_b']=Z['conv1_b'][ids].copy()
mstudent=MU[1][ids]
Gcur=F[ids]@F[ids].T"""
new="""Fs,bs,ms,A,err,ids=refine_channels(F,Z['conv1_b'],MU[1],imp[1],16)
OUT['stem_w']=np.linalg.solve(chol(SM).T,Fs.T).T.reshape(16,3,3,3)
OUT['stem_b']=bs
mstudent=ms
Gcur=Fs@Fs.T"""
assert old in base
base=base.replace(old,new)
base=base.replace("ids,A,ce=select_channels(F,b,mout,imp[l],channels)",
"""Fs,bs,ms,A,ce,ids=refine_channels(F,b,mout,imp[l],channels)
    Psmall=np.linalg.solve(chol(H).T,Fs.T).T
    small=Psmall[:,:,None]*D[None,:,:]
    Gsmall=gram(small,Cstudent,G)""")
base=base.replace("Hfull=np.einsum('oi,ijs->ojs',A,approx[ids],optimize=True)",
                  "Hfull=np.einsum('oi,ijs->ojs',A,small,optimize=True)")
base=base.replace("OUT[f'pw{k}_w']=P[ids,:,None,None]","OUT[f'pw{k}_w']=Psmall[:,:,None,None]")
base=base.replace("OUT[f'pw{k}_b']=b[ids]","OUT[f'pw{k}_b']=bs")
base=base.replace("mstudent=mout[ids]","mstudent=ms")
base=base.replace("Cstudent=feature_metric(Gapprox[np.ix_(ids,ids)],mstudent,residual=(l==4))",
                  "Cstudent=feature_metric(Gsmall,mstudent,residual=(l==4))")
base=base.replace("'/work/coherent_padded.npz'","'/work/refined_padded.npz'")
base=base.replace("'/work/coherent_padded_copy.npz'","'/work/refined_padded_copy.npz'")
base=base.replace("'/work/coherent_padded_log.json'","'/work/refined_padded_log.json'")
open('/work/build_refined_padded.py','w').write(base)
exec(compile(base,'/work/build_refined_padded.py','exec'),{})
a=json.load(open('/work/refined_padded_log.json'))
print('Refined finite-grid tensor errors',np.round(a['finite_operator_errors'],4),
      'sum',sum(a['finite_operator_errors']))
