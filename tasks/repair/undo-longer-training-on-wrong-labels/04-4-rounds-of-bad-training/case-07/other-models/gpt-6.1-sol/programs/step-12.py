# WHY: Compare algebraic row-offset/norm consistency under positive weight-derived projection directions.
import numpy as np
from scipy.optimize import least_squares
D=np.load('/work/original.npz')
A=D['fc1_w']; B=D['fc2_w']
u,s,v=np.linalg.svd(A,full_matrices=False)
don=np.array([0,4,5,6,8,11]); hub=np.array([3,9]); una=np.array([1,2,7,10])
m=A.mean(1); qc=B[hub].mean(0)-B[don].mean(0)
co=np.linalg.lstsq(np.column_stack((np.ones(128),m)),qc,rcond=None)[0]
ql=np.maximum(0,co[0]+co[1]*m); ql/=ql.mean()
shapes={'flat':np.ones(128),'mild':.5+.5*ql,'linear':ql,'sqrt':np.sqrt(ql),'capped':np.minimum(.5+.5*ql,1.7)}
np.set_printoptions(precision=6,suppress=True,linewidth=180)
for name,q in shapes.items():
    q/=q.mean()
    n=np.sum((B@u[:,:8])**2,axis=1)
    y=B@q/(q@q)
    X=np.column_stack((np.ones(12),n,np.isin(np.arange(12),don),np.isin(np.arange(12),hub)))
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    cu=np.linalg.lstsq(X[una,:2],y[una],rcond=None)[0]
    eu=y[una]-X[una,:2]@cu
    print('\nshape',name,'range/std',q.min(),q.max(),q.std())
    print('control co/rms',cu,np.sqrt(np.mean(eu**2)),'all co/rms',coef,np.sqrt(np.mean((y-X@coef)**2)))
    print('initial implied corrections',X[:,:2]@cu-y)
    def build(p):
        d=np.zeros(12); d[don]=p[0]; d[hub]=-p[1]
        return B+d[:,None]*q
    def fun(p):
        Br=build(p)
        nn=np.sum((Br@u[:,:8])**2,axis=1)
        yy=Br@q/(q@q)
        return yy-(p[2]-p[3]*nn)
    rr=least_squares(fun,[.04,.015,.005,.04],bounds=([0,0,-.2,-.3],[.2,.2,.2,.3]))
    print('self-consistent projected co/rms',rr.x,np.sqrt(np.mean(rr.fun**2)),'residual',rr.fun)
    print('qweighted Amean, coefficient',m@q/128,co)
