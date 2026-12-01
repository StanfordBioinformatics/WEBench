# WHY: Optimize a finite formal weight-tensor reconstruction objective, using only source weights and candidate weights.
from pathlib import Path
code = r'''
import numpy as np, math, time
from scipy.special import ndtr, eval_hermitenorm
from scipy.optimize import minimize

z=np.load('/work/tensor_setup.npz')
N=z['N']; c=z['c']; G=z['G']; h=N.shape[0]; r=20; width=N.shape[1]
degree=6
dg=np.diag(G).copy()
S=N.T@N
def coeff(c,v,order):
    s=np.sqrt(1+v); u=c/s
    phi=np.exp(-.5*u*u)/np.sqrt(2*np.pi)
    f=[c*ndtr(u)+v/s*phi, ndtr(u)+c/s**3*phi]
    for n in range(2,order+1):
        f.append((-1.)**n*phi/s**(n-1)*
                 (eval_hermitenorm(n-2,u)-eval_hermitenorm(n,u)/s**2))
    return np.asarray(f)
fs=coeff(c,np.diag(S),degree+2)
source_terms=[]
power=np.ones_like(S)
for n in range(degree+1):
    if n: power=power*S/n
    source_terms.append(np.sum(G*power*np.outer(fs[n],fs[n])))
source_total=sum(source_terms)

def unpack(x):
    a=h*r; b=a+r*width
    return x[:a].reshape(h,r), x[a:b].reshape(r,width), x[b:]

def objective(x,components=False):
    U,B,a=unpack(x)
    X=U@B
    XX=X.T@X; SX=N.T@X
    fx=coeff(a,np.maximum(np.diag(XX),0),degree+2)
    px=np.ones_like(XX); ps=np.ones_like(SX)
    rx=np.zeros_like(XX); rs=np.zeros_like(SX)
    da=np.zeros(width); dv=np.zeros(width)
    losses=[]
    for n in range(degree+1):
        if n:
            rx+=G*px*np.outer(fx[n],fx[n])
            rs+=G*ps*np.outer(fs[n],fx[n])
            px=px*XX/n; ps=ps*SX/n
        gx=G*px; gs=G*ps
        cx=gx@fx[n]; cs=gs.T@fs[n]
        losses.append(source_terms[n]+np.dot(fx[n],cx)-2*np.dot(fx[n],cs))
        df=2*(cx-cs)
        da+=df*fx[n+1]
        dv+=.5*df*fx[n+2]
    gradX=2*(X@rx-N@rs)+2*X*dv
    delta=X-N; delta_b=a-c
    reg=.001*np.sum(delta*delta*dg)+.0001*np.sum(delta_b*delta_b*dg)
    gradX+=.002*delta*dg
    da+=.0002*delta_b*dg
    grad=np.concatenate([(gradX@B.T).ravel(),(U.T@gradX).ravel(),da])
    loss=sum(losses)+reg
    if components: return loss,np.asarray(losses),reg
    return loss,grad

def initial():
    return np.concatenate([z['U'].ravel(),z['B'].ravel(),c])

def save(x,path):
    U,B,a=unpack(x)
    # Rebalance the rank factors without changing their product.
    q,rmat=np.linalg.qr(U)
    B=rmat@B
    A=(z['Z']@z['Li']@q)/z['g'][:,None]
    b=a-z['hcenter']@(A@B)
    np.savez(path,A=np.asarray(A,dtype=np.float64),
             B=np.asarray(B,dtype=np.float64),b_in=np.asarray(b,dtype=np.float64))
'''
Path('/work/tensor_optimizer.py').write_text(code)
exec(compile(code,'/work/tensor_optimizer.py','exec'))
x=initial()
f,g=objective(x)
print('source coefficient tensor energies',source_terms)
print('initial objective/components',objective(x,True))
for i in [0,111,2539,3000,9000,len(x)-1]:
    eps=1e-6
    xp=x.copy(); xm=x.copy();xp[i]+=eps;xm[i]-=eps
    fd=(objective(xp)[0]-objective(xm)[0])/(2*eps)
    print('parameter gradient check',i,fd,g[i],abs(fd-g[i]))
start=time.time();counter=[0]
def callback(x):
    counter[0]+=1
    if counter[0]%50==0:
        print('iteration',counter[0],'weight objective',objective(x,True),'seconds',time.time()-start,flush=True)
res=minimize(objective,x,jac=True,method='L-BFGS-B',callback=callback,
             options={'maxiter':400,'maxcor':20,'ftol':1e-11,'gtol':2e-6,'maxls':30})
print(res.message,'iterations',res.nit,'seconds',time.time()-start)
print('final coefficient objective',objective(res.x,True))
np.save('/work/tensor_parameters.npy',res.x)
save(res.x,'/work/tensor_compressed.npz')
