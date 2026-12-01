# WHY: Minimize a fixed objective made exclusively of source/candidate weight products and tensor contractions.
# The objective never evaluates the source or candidate network on any input.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"

code = r'''
import numpy as np
from scipy.linalg import svd
D=np.load("/work/algebraic_problem.npz")
T=D["T"]; ds=D["d"]; O=D["O"]; G=D["G"]; dg=D["diagG"]
c=float(D["curvature"]); gamma=float(D["gamma"])
n,m=T.shape; r=20
S=T.T@T
Ls=(T*(.5+2*c*ds))@O
Ks=.5*ds+c*ds*ds+c*np.diag(S)
source_q=float(np.sum(G*S*S))
scale=1.0

def unpack(z):
    X=z[:n*r].reshape(n,r)
    Y=z[n*r:n*r+r*m].reshape(r,m)
    d=z[n*r+r*m:]
    return X,Y,d

def objective(z, parts=False):
    X,Y,d=unpack(z)
    V=X@Y
    a=.5+2*c*d
    ldiff=(V*a)@O-Ls
    e=ldiff@O.T
    fl=float(np.sum(ldiff*ldiff))
    gv=2*e*a
    gd=4*c*np.sum(e*V,axis=0)

    C=V.T@V
    H=T.T@V
    fq=2*c*c*(float(np.sum(G*C*C))+source_q-2*float(np.sum(G*H*H)))
    gv+=8*c*c*(V@(G*C)-T@(G*H))

    k=.5*d+c*d*d+c*np.diag(C)
    cdiff=(k-Ks)@O
    fc=float(cdiff@cdiff)
    h=cdiff@O.T
    gv+=4*c*V*h
    gd+=2*a*h

    vd=V-T
    dd=d-ds
    fr=gamma*float(np.sum(vd*vd*dg)+np.sum(dd*dd*dg))
    gv+=2*gamma*vd*dg
    gd+=2*gamma*dd*dg
    f=fl+fq+fc+fr
    grad=np.concatenate([(gv@Y.T).ravel(),(X.T@gv).ravel(),gd])
    if parts:
        return {"total":f,"linear":fl,"quadratic":fq,"trace":fc,"regularizer":fr,
                "bias_shift_norm":float(np.linalg.norm(dd)),
                "bias_shift_range":(float(dd.min()),float(dd.max()))}
    return f,grad

def initial():
    Q=D["X"]; B=D["Y"]
    uy,sy,vy=svd(B,full_matrices=False)
    X=(Q@uy)*np.sqrt(sy)
    Y=np.sqrt(sy)[:,None]*vy
    return np.concatenate([X.ravel(),Y.ravel(),ds])

def save_candidate(z,path):
    X,Y,d=unpack(z)
    A=(D["Linv"]@X)/D["g"][:,None]
    b=d-D["beta"]@(A@Y)
    np.savez(path,A=A.astype(np.float64),B=Y.astype(np.float64),b_in=b.astype(np.float64))
'''
open("/work/tensor_objective.py","w").write(code)
import sys
sys.path.insert(0,"/work")
import tensor_objective as obj
import numpy as np
from scipy.optimize import minimize
z=obj.initial()
f,g=obj.objective(z)
rng=np.random.default_rng(891)
for i in range(4):
    v=rng.normal(size=z.size)
    v/=np.linalg.norm(v)
    step=1e-5
    num=(obj.objective(z+step*v)[0]-obj.objective(z-step*v)[0])/(2*step)
    ana=g@v
    print("weight-objective gradient check",i,num,ana,abs(num-ana))
print("initial",obj.objective(z,parts=True))
count=[0]
def callback(z):
    count[0]+=1
    if count[0]%50==0:
        print("iteration",count[0],obj.objective(z,parts=True),flush=True)
bounds=[(None,None)]*(z.size-512)+[(float(x-.5),float(x+.5)) for x in obj.ds]
res=minimize(obj.objective,z,jac=True,method="L-BFGS-B",bounds=bounds,callback=callback,
             options={"maxiter":500,"maxcor":30,"ftol":2e-11,"gtol":1e-6,"maxls":30})
print("optimizer",res.message,"iterations",res.nit,"evaluations",res.nfev)
print("final",obj.objective(res.x,parts=True),"gradient norm",np.linalg.norm(res.jac))
np.save("/work/tensor_solution.npy",res.x)
obj.save_candidate(res.x,"/work/tensor_candidate.npz")
