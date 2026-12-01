# WHY: Build a robust mixture of analytic weight metrics and repeat the weight-only constrained projection; no examples or network behavior are used.
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import minimize
z=np.load("/work/source_weights.npz")
geo=np.load("/work/projection_geometry.npz")
oldq=np.load("/work/composite_quadratics.npz")
coords,sel=geo["coords"],geo["sel"]
B,it,ws=oldq["B"],oldq["it"],oldq["ws"]
wm=ws.reshape(32,3,15)
v=z["conv2_w"]; d=(v*v).sum((0,2,3))
rf=np.array([(y,x) for y in range(11) for x in range(9)])
R=np.zeros((64,99,32,15))
for o in range(32):
    for s,(u,t) in enumerate(coords):
        for a in range(5):
            for b in range(3):
                R[:,9*(2*a+u+1)+2*b+t+2,o,s]+=v[:,o,a,b]
R=R.reshape(64,99,480); flatR=R.reshape(-1,480)
n=256; f=2*np.pi*np.fft.fftfreq(n)
fy,fx=np.meshgrid(f,f,indexing="ij"); r2=fx*fx+fy*fy
dr=rf[:,None,:]-rf[None,:,:]
ds=coords[:,None,:]-coords[None,:,:]
priors=[(2.,.3),(2.,.5),(2.,.7),(2.5,.4)]
Hs=[]; spatial_covs=[]
for extra,colour_scale in [(0.,2.8),(.5,.1)]:
    mix=np.zeros_like(r2)
    for alpha,blur in priors:
        spec=(r2+(2*np.pi/64)**2)**(-(alpha+extra)/2)*np.exp(-blur**2*r2)
        mix+=spec/spec.mean()/len(priors)
    ac=np.fft.ifft2(mix).real
    Cr=ac[dr[:,:,0]%n,dr[:,:,1]%n]
    Cs=ac[ds[:,:,0]%n,ds[:,:,1]%n]
    spatial_covs.append(Cs)
    CR=np.einsum("pq,kqj->kpj",Cr,R,optimize=True).reshape(-1,480)
    h=flatR.T@CR+np.kron(np.diag(d),Cs)
    Hs.append(colour_scale*(h+h.T)/2)
Q=np.zeros((1440,1440))
for m in range(3):
    mi=np.array([45*o+15*m+s for o in range(32) for s in range(15)])
    Q[np.ix_(mi,mi)]=Hs[0 if m==0 else 1]
diagQ=np.zeros_like(Q)
for o in range(32):
    ss=slice(45*o,45*(o+1)); diagQ[ss,ss]=Q[ss,ss]
Qreg=.5*Q+.5*diagQ
A=Qreg[np.ix_(it,it)]; t=Qreg[np.ix_(it,np.arange(1440))]@ws
D=np.kron(np.eye(3),np.ones((1,9))); N=null_space(D)
base=np.zeros(864); K=np.zeros((864,768)); radius=np.zeros(32)
pdiag=np.zeros(864); es_all=[]; ai_all=[]
for o in range(32):
    ss=slice(45*o,45*(o+1)); tt=slice(27*o,27*(o+1)); uu=slice(24*o,24*(o+1))
    Ai=diagQ[np.ix_(it[tt],it[tt])]
    Ti=diagQ[np.ix_(it[tt],np.arange(45*o,45*(o+1)))]
    dc=wm[o].sum(1)
    H=np.linalg.solve(Ai,D.T); H=H@np.linalg.inv(D@H)
    b=H@dc; base[tt]=b
    chol=np.linalg.cholesky(N.T@Ai@N)
    Ki=np.linalg.solve(chol,N.T).T; K[tt,uu]=Ki
    es=ws[ss]@diagQ[ss,ss]@ws[ss]; eb=b@Ai@b
    assert es>eb
    radius[o]=np.sqrt(es-eb)
    pd=np.linalg.solve(Ai,Ti@ws[ss]); pd+=H@(dc-D@pd)
    cd=pd-b; pdiag[tt]=b+radius[o]/np.sqrt(cd@Ai@cd)*cd
    es_all.append(es); ai_all.append(Ai)
H=K.T@A@K; g=K.T@(A@base-t)
u0=np.zeros((32,24))
for o in range(32):
    tt=slice(27*o,27*(o+1)); uu=slice(24*o,24*(o+1))
    u0[o]=np.linalg.lstsq(K[tt,uu],pdiag[tt]-base[tt],rcond=None)[0]/radius[o]
def objective(u):
    u=u.reshape(32,24); norms=np.linalg.norm(u,axis=1,keepdims=True); unit=u/norms
    x=(unit*radius[:,None]).reshape(-1); hx=H@x
    dx=(2*(hx+g)).reshape(32,24)
    grad=radius[:,None]/norms*(dx-unit*np.sum(dx*unit,axis=1,keepdims=True))
    return x@hx+2*g@x,grad.reshape(-1)
res=minimize(objective,u0.reshape(-1),jac=True,method="L-BFGS-B",
             options={"maxiter":500,"ftol":1e-13,"gtol":1e-9})
u=res.x.reshape(32,24); u/=np.linalg.norm(u,axis=1,keepdims=True)
p=base+K@(u*radius[:,None]).reshape(-1)
w=np.einsum("omij,cm->ocij",p.reshape(32,3,3,3),B)
np.savez("/work/robust_projection.npz",conv1_w=w.astype(np.float64),
         conv1_b=z["conv1_b"].astype(np.float64))
np.savez("/work/answer.npz",conv1_w=w.astype(np.float64),
         conv1_b=z["conv1_b"].astype(np.float64))
def err(pm,metric):
    e=-ws.copy(); e[it]+=pm
    return float(e@metric@e)
print("Priors (equal weights):",priors,"chromatic exponent increment 0.5")
print("Optimizer:",res.success,res.message,"iterations",res.nit)
print("Robust regularized discrepancy: diagonal",err(pdiag,Qreg),"coupled",err(p,Qreg))
print("Robust full composite+local discrepancy: diagonal",err(pdiag,Q),"coupled",err(p,Q))
energy_error=[]
for o in range(32):
    pp=p[27*o:27*(o+1)]
    energy_error.append(abs(pp@ai_all[o]@pp/es_all[o]-1))
print("Maximum relative diagonal energy error:",max(energy_error))
print("Maximum RGB DC error:",np.max(np.abs(w.sum((2,3))-z["conv1_w"].sum((2,3)))))
print("Float32-rounding DC error:",np.max(np.abs(w.astype(np.float32).astype(np.float64).sum((2,3))-z["conv1_w"].sum((2,3)))))
print("Maximum absolute weight:",np.max(np.abs(w)))
old=np.load("/work/composite_coupled.npz")["conv1_w"]
print("Relative Euclidean change from single-prior design:",np.linalg.norm(w-old)/np.linalg.norm(old))
ans=np.load("/work/answer.npz")
assert set(ans.files)=={"conv1_w","conv1_b"}
assert ans["conv1_w"].shape==(32,3,3,3) and ans["conv1_b"].shape==(32,)
assert all(ans[k].dtype==np.float64 and np.isfinite(ans[k]).all() and np.abs(ans[k]).max()<=1e6 for k in ans.files)
assert np.array_equal(ans["conv1_b"],z["conv1_b"])
np.savez("/work/final_weight_audit.npz",priors=np.array(priors),Q=Q,Qreg=Qreg,diagQ=diagQ,
         max_energy_error=max(energy_error),objective=err(p,Qreg))
