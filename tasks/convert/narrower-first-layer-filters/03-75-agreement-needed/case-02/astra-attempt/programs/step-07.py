# WHY: Form and optimize a regularized quadratic objective between convolution weight tensors only; no network is evaluated on an input.
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import minimize
z=np.load("/work/source_weights.npz")
v=z["conv2_w"]
geo=np.load("/work/projection_geometry.npz")
coords=geo["coords"]; sel=geo["sel"]
# Orthogonal colour coordinates: common intensity and two opponent directions.
B=np.array([[1/np.sqrt(3),1/np.sqrt(2),1/np.sqrt(6)],
            [1/np.sqrt(3),-1/np.sqrt(2),1/np.sqrt(6)],
            [1/np.sqrt(3),0,-2/np.sqrt(6)]])
wm=np.einsum("ocij,cm->omij",z["conv1_w"],B).reshape(32,3,15)
ws=wm.reshape(-1)
# R maps first-layer spatial weight coefficients into linear composite kernels.
rf=np.array([(y,x) for y in range(11) for x in range(9)])
R=np.zeros((64,99,32,15))
for o in range(32):
    for s,(u,t) in enumerate(coords):
        for a in range(5):
            for b in range(3):
                y=2*a+(u+1); x=2*b+(t+2)
                R[:,9*y+x,o,s]+=v[:,o,a,b]
R=R.reshape(64,99,480)
flatR=R.reshape(-1,480)
n=256; f=2*np.pi*np.fft.fftfreq(n)
fy,fx=np.meshgrid(f,f,indexing="ij")
r2=fx*fx+fy*fy
dr=rf[:,None,:]-rf[None,:,:]
ds=coords[:,None,:]-coords[None,:,:]
d=(v*v).sum((0,2,3))
# Three independent colour blocks, with the nominal natural-image spectral metric.
Hs=[]
for alpha,colour_scale in [(2.,2.8),(2.5,.1)]:
    spec=(r2+(2*np.pi/64)**2)**(-alpha/2)*np.exp(-.25*r2)
    ac=np.fft.ifft2(spec).real; ac/=ac[0,0]
    Cr=ac[dr[:,:,0]%n,dr[:,:,1]%n]
    Cs=ac[ds[:,:,0]%n,ds[:,:,1]%n]
    CR=np.einsum("pq,kqj->kpj",Cr,R,optimize=True).reshape(-1,480)
    h=flatR.T@CR
    h+=np.kron(np.diag(d),Cs)
    Hs.append(colour_scale*(h+h.T)/2)
# Arrange coefficients in output-channel, colour-mode, spatial order.
Q=np.zeros((1440,1440))
for m in range(3):
    mi=np.array([o*45+m*15+s for o in range(32) for s in range(15)])
    Q[np.ix_(mi,mi)]=Hs[0 if m==0 else 1]
diagQ=np.zeros_like(Q)
for o in range(32):
    sl=slice(45*o,45*(o+1))
    diagQ[sl,sl]=Q[sl,sl]
# A fixed half-strength cross-channel term limits linear-composition compensation.
Qreg=.5*Q+.5*diagQ
it=np.array([o*45+m*15+s for o in range(32) for m in range(3) for s in sel])
A=Qreg[np.ix_(it,it)]
t=Qreg[np.ix_(it,np.arange(1440))]@ws
D=np.kron(np.eye(3),np.ones((1,9)))
N=null_space(D)
base=np.zeros(864)
K=np.zeros((864,768))
radius=np.zeros(32)
pdiag=np.zeros(864)
for o in range(32):
    ss=slice(45*o,45*(o+1)); tt=slice(27*o,27*(o+1)); uu=slice(24*o,24*(o+1))
    Ai=diagQ[np.ix_(it[tt],it[tt])]
    Ti=diagQ[np.ix_(it[tt],np.arange(45*o,45*(o+1)))]
    dc=wm[o].sum(1)
    H=np.linalg.solve(Ai,D.T); H=H@np.linalg.inv(D@H)
    b=H@dc
    base[tt]=b
    chol=np.linalg.cholesky(N.T@Ai@N)
    Ki=np.linalg.solve(chol,N.T).T
    K[tt,uu]=Ki
    es=ws[ss]@diagQ[ss,ss]@ws[ss]
    radius[o]=np.sqrt(max(es-b@Ai@b,1e-20))
    pd=np.linalg.solve(Ai,Ti@ws[ss]); pd+=H@(dc-D@pd)
    cd=pd-b
    pdiag[tt]=b+radius[o]/np.sqrt(cd@Ai@cd)*cd
H=K.T@A@K
g=K.T@(A@base-t)
u0=np.zeros((32,24))
for o in range(32):
    tt=slice(27*o,27*(o+1)); uu=slice(24*o,24*(o+1))
    u0[o]=np.linalg.lstsq(K[tt,uu],pdiag[tt]-base[tt],rcond=None)[0]/radius[o]
def objective(u):
    u=u.reshape(32,24)
    norms=np.linalg.norm(u,axis=1,keepdims=True)
    unit=u/norms
    x=(unit*radius[:,None]).reshape(-1)
    hx=H@x
    val=x@hx+2*g@x
    dx=(2*(hx+g)).reshape(32,24)
    grad=radius[:,None]/norms*(dx-unit*np.sum(dx*unit,axis=1,keepdims=True))
    return val,grad.reshape(-1)
result=minimize(objective,u0.reshape(-1),jac=True,method="L-BFGS-B",
                options={"maxiter":500,"ftol":1e-13,"gtol":1e-9})
u=result.x.reshape(32,24); u/=np.linalg.norm(u,axis=1,keepdims=True)
p=base+K@(radius[:,None]*u).reshape(-1)
def save(name,pm):
    rgb=np.einsum("omij,cm->ocij",pm.reshape(32,3,3,3),B)
    np.savez(name,conv1_w=rgb.astype(np.float64),conv1_b=z["conv1_b"].astype(np.float64))
save("/work/composite_diagonal.npz",pdiag)
save("/work/composite_coupled.npz",p)
def discrepancy(pm,metric):
    e=-ws.copy(); e[it]+=pm
    return e@metric@e
print("optimizer:",result.success,result.message,"iterations",result.nit)
for name,pm in [("diagonal",pdiag),("coupled",p)]:
    print(name,"full-composite+local discrepancy",discrepancy(pm,Q),
          "diagonal discrepancy",discrepancy(pm,diagQ),
          "regularized discrepancy",discrepancy(pm,Qreg))
delta=p-pdiag
print("relative per-filter diagonal metric change:",
      [round(float(np.sqrt(delta[27*o:27*(o+1)]@A[27*o:27*(o+1),27*o:27*(o+1)]@delta[27*o:27*(o+1)])/radius[o]),3)
       for o in range(32)])
print("max DC error:",np.max(np.abs(p.reshape(32,3,9).sum(2)-wm.sum(2))))
np.savez("/work/composite_quadratics.npz",Q=Q,diagQ=diagQ,Qreg=Qreg,it=it,ws=ws,B=B)
