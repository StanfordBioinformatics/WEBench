# WHY: Construct the submitted layer using only kernel norms, spectral projections, and products of supplied weights.
import numpy as np
from scipy.linalg import null_space, cholesky, solve_triangular
from scipy.optimize import minimize
D=np.load("/work/source_weights.npz")
w=D["conv1_w"]; w2=D["conv2_w"]
Q=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
Q/=np.linalg.norm(Q,axis=1)[:,None]
ws=np.einsum("kc,ocuv->okuv",Q,w).reshape(32,3,15)
pos=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
idx=np.flatnonzero(abs(pos[:,1])<=1)
tar=pos[idx]
dif=pos[:,None,:]-pos[None,:,:]
mask=np.array([((pos[:,0]+y>=0)&(pos[:,0]+y<64)&
                (pos[:,1]+x>=0)&(pos[:,1]+x<64))
               for y in range(0,64,2) for x in range(0,64,2)],float)
MM=mask.T@mask/len(mask)

# Infer a four-parameter metric from the balance of folded kernel norms.
# Equal norm is an approximate BN-derived design assumption, not measured behavior.
N=512
f=np.fft.fftfreq(N); fy,fx=np.meshgrid(f,f,indexing="ij")
r2=fx*fx+fy*fy
pixel=(np.sinc(fx)*np.sinc(fy))**2
def make_cov(alpha,cutoff):
    result=[]
    for c in range(3):
        S=(r2+cutoff**2)**(-(alpha+(.6 if c else 0))/2)*pixel
        cov=np.fft.ifft2(S).real
        cov/=cov[0,0]
        result.append(cov)
    return np.array(result)
def metric_objective(p):
    alpha=p[0]; cutoff=np.exp(p[1]); color=np.array([1,*np.exp(p[2:])])
    covs=make_cov(alpha,cutoff)
    Cs=covs[:,dif[:,:,0]%N,dif[:,:,1]%N]
    energy=np.einsum("oci,cij,ocj,c->o",ws,Cs*MM,ws,color)
    return np.var(np.log(energy))
fit=minimize(metric_objective,[2.9,np.log(1/128),np.log(.0695),np.log(.0163)],
             method="L-BFGS-B",
             bounds=[(1.8,4.2),(np.log(1/512),np.log(1/32)),
                     (np.log(.01),np.log(.3)),(np.log(.002),np.log(.15))],
             options={"maxiter":180,"ftol":1e-13})
alpha=float(fit.x[0]); cutoff=float(np.exp(fit.x[1]))
color=np.array([1,*np.exp(fit.x[2:])])
covs=make_cov(alpha,cutoff)
Cs=covs[:,dif[:,:,0]%N,dif[:,:,1]%N]
As=Cs[:,idx,:][:,:,idx]
print("Metric fit:",fit.success,"alpha",alpha,"cutoff",cutoff,
      "colour metric",color,"log-energy dispersion",np.sqrt(fit.fun))

# Direct projection with exact per-colour DC preservation.
qs=[]; wp=[]
for c in range(3):
    A=As[c]
    q=np.linalg.solve(A,np.ones(9)); q/=q.sum()
    P=np.linalg.solve(A,Cs[c][idx,:]).T
    P+=(1-P.sum(axis=1))[:,None]*q
    qs.append(q); wp.append(ws[:,c]@P)
qs=np.array(qs); wp=np.stack(wp,axis=1)
dc=ws.sum(axis=2)[:,:,None]*qs[None,:,:]
def energy(a,C):
    return np.einsum("oci,cij,ocj,c->o",a,C,a,color)
vs=energy(ws,Cs); vp=energy(wp,As); vd=energy(dc,As)
# Restore lost energy, but do not force extra smoothing of DC-dominated filters.
target_energy=np.maximum(vs,vp)
radius=np.sqrt(np.maximum(target_energy-vd,1e-14))

# Build a weights-only quadratic objective: 75% direct kernel error,
# 25% error of the formal conv2-conv1 composed kernels.
R=[]; offsets=[]
for dy in range(-4,5):
    for dx in range(-2,3):
        a=w2[:,:,max(0,dy):min(5,5+dy),max(0,dx):min(3,3+dx)]
        b=w2[:,:,max(0,-dy):min(5,5-dy),max(0,-dx):min(3,3-dx)]
        R.append(np.einsum("oiyx,ojyx->ij",a,b))
        offsets.append([dy,dx])
R=np.array(R); offsets=np.array(offsets)
gain=np.sum(w2*w2,axis=(0,2,3))
dif_big=2*offsets[:,None,None,:]+pos[None,:,None,:]-pos[None,None,:,:]
sel=np.array([i*15+j for i in range(32) for j in idx])
T=null_space(np.ones((1,9)))  # 9 x 8, zero-DC coordinates
Fs=[]; Ks=[]; ls=[]; Hs=[]; rhs_list=[]; constants=[]
z0=np.empty((32,3,8))
for c in range(3):
    corr=covs[c,dif_big[:,:,:,0]%N,dif_big[:,:,:,1]%N]
    Hcomp=np.einsum("dij,dab->iajb",R,corr).reshape(480,480)
    Hdirect=np.einsum("ij,ab->iajb",np.diag(gain),Cs[c]*MM).reshape(480,480)
    Hfull=.75*Hdirect+.25*Hcomp
    Hfull=(Hfull+Hfull.T)/2
    H=Hfull[np.ix_(sel,sel)]
    rhs=Hfull[sel,:]@ws[:,c].ravel()
    const=ws[:,c].ravel()@Hfull@ws[:,c].ravel()
    L=cholesky(T.T@As[c]@T,lower=True)
    F=solve_triangular(L,T.T,lower=True)/np.sqrt(color[c])
    B=np.kron(np.eye(32),F.T)
    d=dc[:,c].ravel()
    K=color[c]*(B.T@H@B)
    ell=color[c]*(B.T@(rhs-H@d))
    K=(K+K.T)/2
    Fs.append(F); Ks.append(K); ls.append(ell)
    Hs.append(H); rhs_list.append(rhs); constants.append(const)
    z0[:,c]=(wp[:,c]-dc[:,c])@T@L*np.sqrt(color[c])
z0*= (radius/np.linalg.norm(z0.reshape(32,-1),axis=1))[:,None,None]
Ks=np.array(Ks); ls=np.array(ls); Fs=np.array(Fs)
def normalize(z):
    norm=np.linalg.norm(z.reshape(32,-1),axis=1)
    return z*(radius/np.maximum(norm,1e-30))[:,None,None],norm
def objective(v):
    v=v.reshape(32,3,8)
    z,norm=normalize(v)
    grad=np.empty_like(z); val=0.
    for c in range(3):
        a=z[:,c].ravel()
        Ka=Ks[c]@a
        val+=a@Ka-2*a@ls[c]
        grad[:,c]=(2*(Ka-ls[c])).reshape(32,8)
    unit=v/np.maximum(norm,1e-30)[:,None,None]
    grad-=unit*np.sum(grad*unit,axis=(1,2))[:,None,None]
    grad*= (radius/np.maximum(norm,1e-30))[:,None,None]
    return val,grad.ravel()
opt=minimize(objective,z0.ravel(),jac=True,method="L-BFGS-B",
             options={"maxiter":400,"ftol":1e-13,"gtol":1e-9,"maxls":40})
z,_=normalize(opt.x.reshape(32,3,8))
wt=dc+np.einsum("oci,cij->ocj",z,Fs)
wn=dc+np.einsum("oci,cij->ocj",z0,Fs)
target=np.einsum("kc,okuv->ocuv",Q,wt.reshape(32,3,3,3))
target=np.asarray(target,dtype=np.float64)
bias=np.array(D["conv1_b"],dtype=np.float64)
np.savez("/work/answer.npz",conv1_w=target,conv1_b=bias)

def report(label,t):
    emb=np.zeros_like(ws); emb[:,:,idx]=t
    err=ws-emb
    combined=0.
    for c in range(3):
        a=t[:,c].ravel()
        combined+=color[c]*(a@Hs[c]@a-2*a@rhs_list[c]+constants[c])
    print(label,"direct spectral relative squared error",energy(err,Cs).sum()/vs.sum(),
          "combined kernel error",combined)
report("Unnormalised projection",wp)
report("Energy-restored direct projection",wn)
report("Final constrained projection",wt)
print("Optimiser:",opt.success,opt.message,"iterations",opt.nit)
print("DC error:",np.max(abs(target.sum(axis=(2,3))-w.sum(axis=(2,3)))))
print("Spectral-energy constraint relative error:",
      np.max(abs(energy(wt,As)-target_energy)/target_energy))
print("Per-filter spectral-energy ratios:",np.round(energy(wt,As)/vs,4))
print("Largest absolute submitted weight:",np.max(abs(target)))
print("Bias unchanged:",np.array_equal(bias,D["conv1_b"]))
np.savez("/work/final_design_diagnostics.npz",alpha=alpha,cutoff=cutoff,color=color,
         source_energy=vs,target_energy=target_energy,projected_energy=vp,
         direct_projection=wp,normalised_projection=wn,final_projection=wt,
         dc_error=np.max(abs(target.sum(axis=(2,3))-w.sum(axis=(2,3)))))
