# WHY: Implement a robust factorization of weight tensors under two algebraic metrics, and check its derivatives.
import numpy as np,sys
sys.path.insert(0,'/work')
code=r'''
import numpy as np
from tensor_factor import coeff
from scipy.optimize import minimize

class MultiTensor:
    def __init__(self,B,t,metric,X,Xi,models,degree=8,ridge=1e-7):
        self.B=B
        self.L=np.linalg.cholesky(metric).T
        self.Bm=self.L@B
        self.Gss=self.Bm.T@self.Bm
        self.cs,_,self.mus=coeff(t,degree)
        self.degree=degree
        self.X=X; self.Xi=Xi
        self.k=24; self.dim=X.shape[1]
        self.ridge=ridge
        self.models=[]
        self.const=0.
        for Qs,weights,i0,strength in models:
            con=sum(weights[d,p-1]*np.sum(self.Gss*np.outer(self.cs[p-1],self.cs[p-1])*Q**p)
                    for d,Q in enumerate(Qs) for p in range(1,degree+1))
            self.models.append(dict(Qs=Qs,ww=weights*strength/con,
                                    Sd=np.array([Q@Xi.T for Q in Qs]),
                                    Jd=np.array([Xi@Q@Xi.T for Q in Qs]),
                                    i0=i0,strength=strength,con=con))
            self.const+=strength
    def calc(self,z,detail=False):
        raw=z[:self.k*self.dim].reshape(self.k,self.dim)
        norm=np.linalg.norm(raw,axis=1)
        V=raw/norm[:,None]
        t=z[self.k*self.dim:]
        Ksc=np.zeros((128,self.k))
        Kcc=np.eye(self.k)*self.ridge
        cache=[]
        for m in self.models:
            J0=m['Jd'][m['i0']]
            std=np.sqrt(np.maximum(np.sum((V@J0)*V,axis=1),1e-16))
            tn=t/std
            c,dc,mu=coeff(tn,self.degree)
            q=np.array([c[p-1]*std**(1-p) for p in range(1,self.degree+1)])
            Zs=m['Sd']@V.T
            Rs=np.array([V@J@V.T for J in m['Jd']])
            for d in range(len(Zs)):
                for p in range(1,self.degree+1):
                    w=m['ww'][d,p-1]
                    Ksc+=w*np.outer(self.cs[p-1],q[p-1])*Zs[d]**p
                    Kcc+=w*np.outer(q[p-1],q[p-1])*Rs[d]**p
            cache.append((std,tn,c,dc,mu,q,Zs,Rs))
        Kcc=(Kcc+Kcc.T)*0.5
        C=np.linalg.solve(Kcc,(self.B@Ksc).T).T
        Cm=self.L@C
        Gsc=self.Bm.T@Cm; Gcc=Cm.T@Cm
        loss=self.const-2*np.sum(Gsc*Ksc)+np.sum(Gcc*Kcc)
        gv=np.zeros_like(V); gt=np.zeros(self.k)
        residuals=[]
        means=[]
        for m,ca in zip(self.models,cache):
            std,tn,c,dc,mu,q,Zs,Rs=ca
            gq=np.zeros_like(q)
            pieces=np.zeros(self.degree)
            for d,(Z,R,J,Sd) in enumerate(zip(Zs,Rs,m['Jd'],m['Sd'])):
                for p in range(1,self.degree+1):
                    w=m['ww'][d,p-1]
                    sc=np.outer(self.cs[p-1],q[p-1])
                    cc=np.outer(q[p-1],q[p-1])
                    H=Gcc*cc*R**(p-1)
                    gv+=w*(-2*p*(Gsc*sc*Z**(p-1)).T@Sd+
                           p*(H@V@J.T+H.T@V@J))
                    gq[p-1]+=w*(-2*np.sum(Gsc*self.cs[p-1,:,None]*Z**p,axis=0)+
                                ((Gcc*R**p)+(Gcc*R**p).T)@q[p-1])
                    if detail:
                        constant=np.sum(self.Gss*np.outer(self.cs[p-1],self.cs[p-1])*m['Qs'][d]**p)
                        pieces[p-1]+=w*(constant-2*np.sum(Gsc*sc*Z**p)+np.sum(Gcc*cc*R**p))
            gs=np.zeros(self.k)
            for p in range(1,self.degree+1):
                gt+=gq[p-1]*std**(-p)*dc[p-1]
                gs+=gq[p-1]*std**(-p)*((1-p)*c[p-1]-tn*dc[p-1])
            gv+=gs[:,None]*(V@m['Jd'][m['i0']])/std[:,None]
            if detail:
                residuals.append(pieces/m['strength'])
                means.append(std*mu)
        gv=(gv-np.sum(gv*V,axis=1)[:,None]*V)/norm[:,None]
        if detail:
            return loss,V,t,C,np.array(residuals),np.array(means)
        return loss,np.r_[gv.ravel(),gt]
    def optimize(self,V,t,iterations=700):
        z=np.r_[V.ravel(),np.broadcast_to(t,(self.k,))]
        bounds=[(None,None)]*(self.k*self.dim)+[(-.65,.65)]*self.k
        return minimize(self.calc,z,jac=True,method='L-BFGS-B',bounds=bounds,
                        options=dict(maxiter=iterations,ftol=1e-12,gtol=1e-7,maxcor=20))

def make_object():
    T=np.load('/work/tensor_source.npz')
    M=np.load('/work/spatial_metrics.npz')
    return MultiTensor(T['B'],T['t'],np.load('/work/output_metric.npy'),M['X'],M['Xi'],
                       [(T['Q'][None],np.ones((1,8)),0,.5),
                        (M['Qd'],M['weights'],7,.5)])
'''
open('/work/multi_tensor.py','w').write(code)
from multi_tensor import make_object
T=np.load('/work/tensor_source.npz')
M=np.load('/work/spatial_metrics.npz')
old=np.load('/work/factor_simple_89.npz')
R=old['V']@np.linalg.inv(T['X'])
V=R@M['X']
sc=np.linalg.norm(V,axis=1)
V/=sc[:,None]
z=np.r_[V.ravel(),old['t']/sc]
obj=make_object()
loss,grad=obj.calc(z)
rng=np.random.default_rng(4)
for j in list(rng.choice(len(z)-24,5,replace=False))+[len(z)-1,len(z)-5]:
    zp=z.copy(); zm=z.copy(); zp[j]+=1e-5; zm[j]-=1e-5
    num=(obj.calc(zp)[0]-obj.calc(zm)[0])/2e-5
    print('gradient',j,grad[j],num)
print('initial multi-metric objective',loss)
print('model tensor norms',[m['con'] for m in obj.models])
np.savez('/work/multi_initial.npz',V=V,t=old['t']/sc)
