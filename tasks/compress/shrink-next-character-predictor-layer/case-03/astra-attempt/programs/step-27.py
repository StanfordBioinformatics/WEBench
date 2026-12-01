# WHY: Optimize a robust mixture of two parameter-only tensor norms, avoiding reliance on a single estimated input geometry.
from pathlib import Path
code=r'''
import numpy as np, math
from scipy.special import ndtr, eval_hermitenorm
w=dict(np.load('/work/source_weights.npz'))
w={k:np.asarray(v,dtype=np.float64) for k,v in w.items()}
z=np.load('/work/tensor_setup_sensitive.npz')
Z=z['Z'];g=z['g'];L=z['L'];mc=z['mz']@Z
M=Z.T@(g[:,None]*w['l0_mlp_in_w'])
eta0=w['l0_ln2_b']@w['l0_mlp_in_w']+w['l0_mlp_in_b']
P=np.eye(128)-np.ones((128,128))/128
O=w['l0_mlp_out_w']@P;G=O@O.T;dg=np.diag(G)
degree=8;h=127;r=20;width=512
def coeff(c,v,order):
    s=np.sqrt(1+v);u=c/s;ph=np.exp(-u*u/2)/np.sqrt(2*np.pi)
    f=[c*ndtr(u)+v/s*ph,ndtr(u)+c/s**3*ph]
    for n in range(2,order+1):
        f.append((-1.)**n*ph/s**(n-1)*(eval_hermitenorm(n-2,u)-eval_hermitenorm(n,u)/s**2))
    return np.array(f)
def setup(N,c):
    S=N.T@N;fs=coeff(c,np.diag(S),degree+2)
    power=np.ones_like(S);st=[]
    for n in range(degree+1):
        if n:power=power*S/n
        st.append(np.sum(G*power*np.outer(fs[n],fs[n])))
    return N,c,fs,np.array(st)
models=[setup(M,eta0),setup(L@M,eta0+mc@M)]
weights=np.array([.5/sum(md[3][1:]) for md in models])
def term(X,a,model):
    N,c,fs,st=model
    XX=X.T@X;SX=N.T@X
    fx=coeff(a,np.maximum(np.diag(XX),0),degree+2)
    px=np.ones_like(XX);ps=np.ones_like(SX)
    rx=np.zeros_like(XX);rs=np.zeros_like(SX)
    da=np.zeros(width);dv=np.zeros(width);loss=0.
    for n in range(degree+1):
        if n:
            rx+=G*px*np.outer(fx[n],fx[n])
            rs+=G*ps*np.outer(fs[n],fx[n])
            px=px*XX/n;ps=ps*SX/n
        cx=(G*px)@fx[n];cs=(G*ps).T@fs[n]
        loss+=st[n]+fx[n]@cx-2*fx[n]@cs
        df=2*(cx-cs);da+=df*fx[n+1];dv+=.5*df*fx[n+2]
    gx=2*(X@rx-N@rs)+2*X*dv
    delta=X-N;db=a-c
    loss+=.001*np.sum(delta*delta*dg)+.0001*np.sum(db*db*dg)
    gx+=.002*delta*dg;da+=.0002*db*dg
    return loss,gx,da
def unpack(x):
    n=h*r;m=n+r*width
    return x[:n].reshape(h,r),x[n:m].reshape(r,width),x[m:]
def objective(x,detail=False):
    U,B,eta=unpack(x);Mh=U@B
    f0,g0,a0=term(Mh,eta,models[0])
    f1,g1,a1=term(L@Mh,eta+mc@Mh,models[1])
    GM=weights[0]*g0+weights[1]*(L.T@g1+np.outer(mc,a1))
    ge=weights[0]*a0+weights[1]*a1
    loss=weights@[f0,f1]
    grad=np.concatenate([(GM@B.T).ravel(),(U.T@GM).ravel(),ge])
    if detail:return loss,[f0,f1],weights*np.array([f0,f1])
    return loss,grad
def from_file(path):
    p=np.load(path);U=Z.T@(g[:,None]*p['A']);B=p['B']
    eta=w['l0_ln2_b']@(p['A']@B)+p['b_in']
    return np.concatenate([U.ravel(),B.ravel(),eta])
def save(x,path):
    U,B,eta=unpack(x)
    U,R=np.linalg.qr(U);B=R@B
    A=(Z@U)/g[:,None]
    b=eta-w['l0_ln2_b']@(A@B)
    np.savez(path,A=A.astype(np.float64),B=B.astype(np.float64),b_in=b.astype(np.float64))
'''
Path('/work/robust_optimizer.py').write_text(code)
env={};exec(compile(code,'robust_weight_tensor_objective','exec'),env)
import numpy as np,time
from scipy.optimize import minimize
U,s,Vt=np.linalg.svd(env['M'],full_matrices=False)
xs=np.concatenate([U[:,:20].ravel(),(s[:20,None]*Vt[:20]).ravel(),env['eta0']])
choices=[xs,env['from_file']('/work/tensor_sensitive.npz'),env['from_file']('/work/tensor_protected.npz')]
scores=[env['objective'](x,True) for x in choices]
print('source coefficient energies',[md[3] for md in env['models']],flush=True)
print('initial weight-only objectives',scores,flush=True)
x=choices[int(np.argmin([s[0] for s in scores]))]
f,gr=env['objective'](x)
for k in [0,7000,len(x)-1]:
    xx=x.copy();yy=x.copy();xx[k]+=1e-6;yy[k]-=1e-6
    print('mixture parameter gradient check',k,(env['objective'](xx)[0]-env['objective'](yy)[0])/2e-6,gr[k])
start=time.time();count=[0]
def cb(x):
    count[0]+=1
    if count[0]%150==0:print('iteration',count[0],env['objective'](x,True),'seconds',time.time()-start,flush=True)
res=minimize(env['objective'],x,jac=True,method='L-BFGS-B',callback=cb,
             options={'maxiter':900,'maxcor':30,'ftol':3e-12,'gtol':1e-7,'maxls':30})
print(res.message,'iterations',res.nit,'final weight objective',env['objective'](res.x,True))
np.save('/work/robust_parameters.npy',res.x)
env['save'](res.x,'/work/tensor_robust.npz')
env['save'](res.x,'/work/answer.npz')
