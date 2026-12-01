# WHY: Define and gradient-check a weight-row kernel comparison; no network inputs are evaluated.
import numpy as np
from pathlib import Path
code = r'''
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss

_nodes,_weights=leggauss(48)
INVROOT2PI=1/np.sqrt(2*np.pi)

def row_kernel(X,u,Y,v,self_kernel=False):
    # X,Y are transformed WEIGHT ROWS, not observations or activations.
    vx=np.maximum(np.sum(X*X,axis=1),1e-16)
    vy=np.maximum(np.sum(Y*Y,axis=1),1e-16)
    sx=np.sqrt(vx); sy=np.sqrt(vy)
    a=u/sx; b=v/sy
    rho=np.clip((X@Y.T)/np.outer(sx,sy),-.9999999,.9999999)
    aa=a[:,None]; bb=b[None,:]
    pa=ndtr(a); pb=ndtr(b)
    fa=np.exp(-.5*a*a)*INVROOT2PI
    fb=np.exp(-.5*b*b)*INVROOT2PI
    P=np.outer(pa,pb)
    for node,weight in zip(_nodes,_weights):
        t=.5*rho*(node+1)
        d=np.maximum(1-t*t,1e-15)
        P+=weight*.5*rho/(2*np.pi)*np.exp(
            -(aa*aa-2*aa*bb*t+bb*bb)/(2*d))/np.sqrt(d)
    s=np.sqrt(np.maximum(1-rho*rho,1e-15))
    ta=(aa-rho*bb)/s
    tb=(bb-rho*aa)/s
    cta=ndtr(ta); ctb=ndtr(tb)
    fta=np.exp(-.5*ta*ta)*INVROOT2PI
    ftb=np.exp(-.5*tb*tb)*INVROOT2PI
    f2=np.exp(-(aa*aa-2*rho*aa*bb+bb*bb)/(2*s*s))/(2*np.pi*s)
    K=np.outer(sx,sy)*((rho+aa*bb)*P+
        aa*fb[None,:]*cta+bb*fa[:,None]*ctb+s*s*f2)
    du=sy[None,:]*(bb*P+fb[None,:]*cta+rho*fa[:,None]*ctb)
    dv=sx[:,None]*(aa*P+fa[:,None]*ctb+rho*fb[None,:]*cta)
    dx=.5*fa[:,None]/sx[:,None]*sy[None,:]*(
        (bb-rho*aa)*ctb+s*ftb)
    dy=.5*fb[None,:]/sy[None,:]*sx[:,None]*(
        (aa-rho*bb)*cta+s*fta)
    if self_kernel:
        ix=np.arange(len(u))
        K[ix,ix]=(vx+u*u)*pa+u*sx*fa
        P[ix,ix]=pa
        du[ix,ix]=sx*fa+u*pa
        dv[ix,ix]=du[ix,ix]
        dx[ix,ix]=0.
        dy[ix,ix]=0.
    return K,P,du,dv,dx,dy

class WeightGeometry:
    def __init__(self):
        w=np.load("/work/source_weights.npz")
        d=np.load("/work/weight_metrics.npz")
        self.W2=w["W2"]; self.b2=w["b2"]; W3=w["W3"]
        self.modes=[]
        for C,m,p in zip(d["C"],d["m"],d["mix"]):
            e,U=np.linalg.eigh(C)
            R=(U*np.sqrt(np.maximum(e,1e-12)))@U.T
            S=self.W2@R
            u=self.W2@m+self.b2
            G=S@S.T
            contrasts=[]; energy=[]
            for i in range(10):
                for j in range(i):
                    z=W3[i]-W3[j]
                    contrasts.append(z); energy.append(z@G@z)
            contrasts=np.array(contrasts); energy=np.array(energy)
            weights=1/np.sqrt(np.maximum(energy,.1*np.median(energy)))
            weights/=weights.mean()
            Q=(contrasts.T*weights)@contrasts/10
            Q+=.05*np.diag(np.diag(Q))
            Kss=row_kernel(S,u,S,u,True)[0]
            self.modes.append((R,m,p,S,u,Q,np.sum(Q*Kss)))
        self.scale=sum(p*const for R,m,p,S,u,Q,const in self.modes)

    def objective(self,x,grad=True):
        A=x[:768].reshape(128,6)
        B=x[768:1536].reshape(6,128)
        bp=x[1536:]
        M=A@B
        gm=np.zeros_like(M); gb=np.zeros(128); value=0.
        for R,m,p,S,u,Q,const in self.modes:
            T=M@R; v=M@m+bp
            Ktt,Ptt,dut,dvt,dxt,dyt=row_kernel(T,v,T,v,True)
            Kst,Pst,dus,dvs,dxs,dys=row_kernel(S,u,T,v,False)
            value+=p*(const+np.sum(Q*Ktt)-2*np.sum(Q*Kst))
            if grad:
                gt=4*np.sum(Q*dxt,axis=1)[:,None]*T+2*(Q*Ptt)@T
                gt-=4*np.sum(Q*dys,axis=0)[:,None]*T+2*(Q*Pst).T@S
                gv=2*np.sum(Q*dut,axis=1)-2*np.sum(Q*dvs,axis=0)
                gm+=p*(gt@R.T+np.outer(gv,m))
                gb+=p*gv
        value/=self.scale
        if not grad: return float(value)
        g=np.r_[ (gm@B.T).ravel(), (A.T@gm).ravel(),gb]/self.scale
        return float(value),g

def pack(path):
    z=np.load(path)
    return np.r_[z["A"].ravel(),z["B"].ravel(),z["b2p"]]
'''
Path("/work/geometry_refine.py").write_text(code)
import sys
sys.path.insert(0,"/work")
from geometry_refine import WeightGeometry,pack
obj=WeightGeometry()
x=pack("/work/answer.npz")
val,g=obj.objective(x)
print("weight-kernel objective:",val,"gradient norm:",np.linalg.norm(g))
rng=np.random.default_rng(947)
for j in range(4):
    # Directions in parameter space only, never network inputs.
    v=rng.normal(size=x.shape); v/=np.linalg.norm(v)
    eps=1e-4
    fd=(obj.objective(x+eps*v,False)-obj.objective(x-eps*v,False))/(2*eps)
    an=g@v
    print("parameter derivative",j,"analytic",an,"finite difference",fd,
          "absolute difference",abs(an-fd))
