# WHY: Refine the design by least squares between weight tensors only.
# The objective is a sum of Frobenius errors for orders 0,2,...,16.
# It does not evaluate networks, use individual inputs, or use EXECUTE results.
import numpy as np, scipy.optimize as opt, time, json, os
z=np.load('/work/source_arrays.npz'); st=np.load('/work/structure.npz')
geo=np.load('/work/base_geometry.npz'); af=np.load('/work/affine_design.npz')
mom=np.load('/work/moments.npz')
w,b,a=[z[k] for k in ('src_W','src_b','src_A')]
R=geo['R']; mu=mom['mu']; L,c0,U,sv=[af[k] for k in ('L','c0','U','s')]
ids=np.r_[st['non'],st['cancel']]
T=np.column_stack([w[ids],b[ids]])
Sraw=T@R; sn=np.linalg.norm(Sraw,axis=1)
S=Sraw/sn[:,None]; B=a[:,ids]*sn[None,:]/2
orders=np.arange(2,17,2)
weights=4./orders**3
den=1+weights.sum()
def kernels(X,deriv=False):
    K=np.ones_like(X)/den
    D=np.zeros_like(X)
    for p,lam in zip(orders,weights/den):
        K+=lam*X**p
        if deriv:D+=p*lam*X**(p-1)
    return (K,D) if deriv else K
Kss=kernels(S@S.T)
source_const=np.sum((B.T@B)*Kss)
# Save exact weight-tensor objective configuration for audit.
np.savez('/work/tensor_objective.npz',S=S,B=B,orders=orders,weights=weights/den,weight0=1/den)
print('R singular extrema',np.linalg.svd(R,compute_uv=False)[[0,-1]])
reports=[]
for rank in (10,11,12):
    old=np.load(f'/work/candidate_r{rank}.npz'); q=84-rank
    vh=np.column_stack([old['V'][:q],old['d'][:q]])
    Z0=vh@R; scale=np.linalg.norm(Z0,axis=1)
    Z0=Z0/scale[:,None]; Cref=old['C'][:,:q]*scale[None,:]
    ridge=1e-7
    history=[]
    def calc(flat,return_factors=False):
        Z=flat.reshape(q,129)
        ns=np.linalg.norm(Z,axis=1)
        Q=Z/ns[:,None]
        Ktt,Dtt=kernels(Q@Q.T,True)
        Kts,Dts=kernels(Q@S.T,True)
        rhs=B@Kts.T+ridge*Cref
        C=np.linalg.solve(Ktt+ridge*np.eye(q),rhs.T).T
        val=source_const+np.sum((C.T@C)*Ktt)-2*np.sum((C.T@B)*Kts)
        val+=ridge*np.sum((C-Cref)**2)
        if return_factors:return val,Q,C
        grad=2*((C.T@C)*Dtt)@Q-2*((C.T@B)*Dts)@S
        grad=(grad-(grad*Q).sum(axis=1)[:,None]*Q)/ns[:,None]
        return float(val),grad.ravel()
    start=calc(Z0.ravel())[0]
    tick=time.time()
    result=opt.minimize(calc,Z0.ravel(),method='L-BFGS-B',jac=True,
                        options={'maxiter':500,'ftol':1e-12,'gtol':2e-8,'maxls':30,'maxcor':20})
    val,Q,C=calc(result.x,True)
    # Transform optimized weight directions back to the original input coordinates.
    tv=np.linalg.solve(R.T,Q.T).T
    carrierC=U[:,:rank]; F=carrierC.T@L
    lower=np.maximum(F,0)@z['box_lo']+np.minimum(F,0)@z['box_hi']
    shift=1-lower
    V=np.vstack([tv[:,:128],F]); d=np.r_[tv[:,128],shift]
    Cout=np.column_stack([C,carrierC])
    e=c0+(L-carrierC@F)@mu-carrierC@shift
    file=f'/work/tensor_r{rank}.npz'
    np.savez(file,V=V,d=d,C=Cout,e=e)
    total=val+np.sum(sv[rank:]**2)
    report=dict(rank=rank,file=file,tensor_start=float(start),tensor_final=float(val),
                affine_cost=float(np.sum(sv[rank:]**2)),total=float(total),
                iterations=int(result.nit),success=bool(result.success))
    reports.append(report)
    print(report,'seconds',round(time.time()-tick,2),'max|weight|',
          max(np.abs(v).max() for v in (V,d,Cout,e)))
json.dump(reports,open('/work/tensor_reports.json','w'))
best=min(reports,key=lambda r:r['total'])
import shutil
shutil.copyfile('/work/answer.npz','/work/initial_answer.npz')
shutil.copyfile(best['file'],'/work/answer.npz')
print('Selected using weight tensors only:',best)
# Raw input files for comparing with the source runs already available.
for j in range(10):
 np.save(f'/work/recheck_{j:02}.npy',z['calibration'][16*j:16*(j+1)])
