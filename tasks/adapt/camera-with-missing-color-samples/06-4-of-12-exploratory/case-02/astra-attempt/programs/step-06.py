# WHY: Construct a spatial covariance extension and project an effective linear
# weight tensor onto the camera's observations over conv2's receptive field.
# This does not evaluate a network on any input.
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr
Z=np.load("/work/source_weights.npz")
P=np.load("/work/projection.npz")
C=np.load("/work/spatial_components.npz")
MC=np.load("/work/mean_correction.npz")
colors=C["colors"]; ic=np.linalg.inv(colors)
rx=np.diag(ic@C["Cx"]@ic.T)
ry=np.diag(ic@C["Cy"]@ic.T)
rd=np.diag(ic@C["Cd"]@ic.T)
params=[]
for j in range(3):
    lx,ly=-np.log(rx[j]),-np.log(ry[j])
    def diag_corr(a):
        return np.exp(-a*np.log(np.expm1(lx/a)+np.exp(ly/a)))
    a=brentq(lambda a:diag_corr(a)-rd[j],0.002,1000)
    ux=np.expm1(lx/a); uy=np.expm1(ly/a)
    params.append((a,ux,uy))
print("Rational-quadratic covariance parameters:",params)

# Cell-major, colour-major, then site-major order.
cells=[(h,w) for h in range(5) for w in range(3)]
sites=[(a,b) for a in range(2) for b in range(2)]
coords=[]; channels=[]
for h,w in cells:
    for c in range(3):
        for a,b in sites:
            coords.append((2*h+a,2*w+b)); channels.append(c)
coords=np.array(coords); channels=np.array(channels)
dy=coords[:,None,0]-coords[None,:,0]
dx=coords[:,None,1]-coords[None,:,1]
SG=np.zeros((180,180))
for j,(a,ux,uy) in enumerate(params):
    col=colors[channels,j]
    SG+=col[:,None]*col[None,:]*(1+ux*dx**2+uy*dy**2)**(-a)
AG=np.kron(np.eye(15),P["camera"])
TG=SG@AG.T@np.linalg.inv(AG@SG@AG.T)

F=Z["conv1_w"].reshape(96,12)
B=F*(Z["bn1_g"]/np.sqrt(Z["bn1_var"]+1e-5))[:,None]
mu=np.repeat(P["mu"],4)
mz=B@mu-Z["bn1_g"]*Z["bn1_mean"]/np.sqrt(Z["bn1_var"]+1e-5)+Z["bn1_b"]
v0=np.einsum("oi,ij,oj->o",B,P["covariance"],B)
v1=v0*P["retention"]
d0=ndtr(mz/np.sqrt(v0))
d1=ndtr(mz/np.sqrt(v1))
L=np.concatenate([Z["conv2_w"][:,:,h,w]@(d0[:,None]*B)
                  for h,w in cells],axis=1)
LG=L@TG
TL=np.kron(np.eye(15),P["projection"])
LL=L@TL
ES=SG-TG@AG@SG
EL=(np.eye(180)-TL@AG)@SG@(np.eye(180)-TL@AG).T
var=np.einsum("oi,ij,oj->o",L,SG,L)
errg=np.einsum("oi,ij,oj->o",L,ES,L)
errl=np.einsum("oi,ij,oj->o",L,EL,L)
print("Linear-component retained variance, local:",
      np.percentile(1-errl/var,[0,25,50,75,100]))
print("Linear-component retained variance, wide:",
      np.percentile(1-errg/var,[0,25,50,75,100]))
print("Linear variance / stored bn2_var:",
      np.percentile(var/Z["bn2_var"],[0,25,50,75,100]))
print("Local covariance extension relative discrepancy:",
      np.linalg.norm(SG[:12,:12]-P["covariance"])/np.linalg.norm(P["covariance"]))

# Weight-based cost of reserving channels: second-layer sensitivity times
# the projected nonlinear residual's analytic quadratic energy.
s=np.sqrt(v1); t=mz/s
m1=MC["projected_marginal_mean"]
e2=(v1+mz*mz)*ndtr(t)+mz*s*np.exp(-t*t/2)/np.sqrt(2*np.pi)
nonlin=np.maximum(e2-m1*m1-d1*d1*v1,0)
alpha=np.sqrt(P["retention"])
s2=Z["bn2_g"]/np.sqrt(Z["bn2_var"]+1e-5)
sensitivity=np.sum((Z["conv2_w"]*s2[:,None,None,None])**2,axis=(0,2,3))
cost=sensitivity*alpha**2*nonlin
reserve=np.argsort(cost)[:5]
print("Five reserve channels:",reserve)
print("Their retention:",P["retention"][reserve])
print("Their combined fraction of residual energy:",
      cost[reserve].sum()/cost.sum())
np.savez("/work/wide_projection.npz",covariance=SG,camera=AG,projection=TG,
         linear_source=L,linear_global=LG,linear_local=LL,
         d0=d0,d1=d1,alpha=alpha,reserve=reserve)
