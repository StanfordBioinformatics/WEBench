# WHY: Build the final boundary-aware camera compensation by solving a regularized coefficient-space inverse; no network is evaluated.
import numpy as np
from scipy.optimize import nnls
from scipy.special import roots_jacobi, roots_hermitenorm

D=np.load("/work/original.npz")
names=[k for k in D.files if not k.startswith("cam_")]
w=D["conv1_w"].reshape(32,45)
A=D["cam_gain"][0]*D["cam_mix"]
gamma=D["cam_gamma"]; blur=D["cam_blur"]; noise=D["cam_noise"]
lengths=np.array([.5,1.,2.,4.,8.,16.,32.])
directions=np.array([[1.,1.,1.],[1.,-1.,0.],[.5,.5,-1.]])

# Explicit linear blur operator with the specified reflection convention.
n=64
B=np.zeros((n,n))
for i in range(n):
    for t,value in zip(range(-5,6),blur):
        j=i+t
        if j<0: j=-j
        if j>=n: j=2*(n-1)-j
        B[i,j]+=value

def selectors(offsets):
    S=np.zeros((32,len(offsets),64))
    for q in range(32):
        for j,t in enumerate(offsets):
            p=2*q+t
            if 0<=p<64: S[q,j,p]=1.
    return S

Sy=selectors(range(-1,2)); Sx=selectors(range(-2,3))
my=Sy.sum(2); mx=Sx.sum(2)
maskmean=np.kron(my.mean(0),mx.mean(0))
masksecond=np.kron(my.T@my/32,mx.T@mx/32)
maskcov=masksecond-np.outer(maskmean,maskmean)
dc=np.einsum("ocp,p->oc",w.reshape(32,3,15),maskmean)
mean_beta=np.linalg.lstsq(np.column_stack([-dc,np.ones(32)]),
                          D["conv1_b"],rcond=None)[0]
mean=mean_beta[:3]

def restrict_all(S,M):
    return np.einsum("qai,ij,qbj->qab",S,M,S,optimize=True)
space=[]
d=np.arange(64)[:,None]-np.arange(64)[None,:]
for ell in lengths:
    C=np.exp(-d*d/(2*ell**2))
    CB=C@B.T
    BC=B@C@B.T
    py=restrict_all(Sy,C).mean(0); px=restrict_all(Sx,C).mean(0)
    pby=restrict_all(Sy,CB).mean(0); pbx=restrict_all(Sx,CB).mean(0)
    bby=restrict_all(Sy,BC); bbx=restrict_all(Sx,BC)
    space.append(dict(pp=np.kron(py,px),pb=np.kron(pby,pbx),
                      bb=np.kron(bby.mean(0),bbx.mean(0)),
                      by=bby,bx=bbx))

# Infer a positive stationary metric from the folded first-layer scales.
mean_source_cov=np.kron(np.outer(mean,mean),maskcov)
mean_energy=np.einsum("ij,jk,ik->i",w,mean_source_cov,w)
features=[]
for v in directions:
    for S in space:
        metric=np.kron(np.outer(v,v),S["pp"])
        features.append(np.einsum("ij,jk,ik->i",w,metric,w))
F=np.asarray(features).T
coeff,_=nnls(F,1-mean_energy)
coeff=coeff.reshape(3,len(lengths))
Q=[sum(coeff[c,l]*np.outer(v,v) for c,v in enumerate(directions))
   for l in range(len(lengths))]
Rpp=sum(np.kron(q,S["pp"]) for q,S in zip(Q,space))
Rpb=sum(np.kron(q,S["pb"]) for q,S in zip(Q,space))
Rbb=sum(np.kron(q,S["bb"]) for q,S in zip(Q,space))

# Scalar camera moments over bounded beta measures, fixed by the weight metric.
b2=np.convolve(blur,blur); offsets=np.arange(-10,11)
Cbb0=sum(q*(np.sum(b2*np.exp(-offsets**2/(2*ell**2)))**2)
         for q,ell in zip(Q,lengths))
mu=.5+A@mean/4
var_u=np.diag(A@Cbb0@A.T)/16
lo=.5-.5*A.sum(1); hi=.5+.5*A.sum(1)
he,hw=roots_hermitenorm(64); hw/=np.sqrt(2*np.pi)
means=[]; slopes=[]; residuals=[]; sensor_variances=[]; beta_shapes=[]
for c in range(3):
    m=(mu[c]-lo[c])/(hi[c]-lo[c])
    variance=var_u[c]/(hi[c]-lo[c])**2
    concentration=m*(1-m)/variance-1
    aa=m*concentration; bb=(1-m)*concentration
    assert aa>0 and bb>0
    beta_shapes.append((aa,bb))
    z,weights=roots_jacobi(256,bb-1,aa-1)
    weights/=weights.sum()
    u=lo[c]+(hi[c]-lo[c])*(z+1)/2
    sensor=np.clip(u[:,None]+np.sqrt(noise[0]**2+noise[1]**2*u[:,None])*he,0,1)
    response=.5*(2*sensor)**gamma[c]
    f=response@hw
    v_noise=(response**2)@hw-f*f
    m_response=weights@f
    slope=weights@((u-mu[c])*(f-m_response))/var_u[c]
    residual=weights@(f-m_response-slope*(u-mu[c]))**2
    means.append(m_response); slopes.append(slope)
    residuals.append(residual); sensor_variances.append(weights@v_noise)
means=np.array(means); slopes=np.array(slopes)
residuals=np.array(residuals); sensor_variances=np.array(sensor_variances)
camera_mean=4*(means-.5)
L=np.diag(slopes)@A
T=np.kron(L,np.eye(15))

# Positive quadratic kernel for the concave response's unrepresented curvature.
Qu=[A@q@A.T/16 for q in Q]
Rquadratic=np.zeros((45,45))
for l in range(len(lengths)):
    for j in range(len(lengths)):
        yy=np.mean(space[l]["by"]*space[j]["by"],axis=0)
        xx=np.mean(space[l]["bx"]*space[j]["bx"],axis=0)
        Rquadratic+=np.kron(Qu[l]*Qu[j],np.kron(yy,xx))
scale=np.repeat(4*np.sqrt(residuals)/var_u,15)
Rnonlinear=Rquadratic*np.outer(scale,scale)
Rnoise=np.diag(np.kron(16*sensor_variances,maskmean))
Rsource=Rpp+mean_source_cov
Rcamera=(T@Rbb@T.T+Rnonlinear+Rnoise
         +np.kron(np.outer(camera_mean,camera_mean),maskcov))
Rcross=Rpb@T.T+np.kron(np.outer(mean,camera_mean),maskcov)
Rcamera=(Rcamera+Rcamera.T)/2

# Finite-support inverse, followed by source-metric filter norm preservation.
K=np.linalg.solve(Rcamera,(w@Rcross).T).T
source_norm2=np.einsum("ij,jk,ik->i",w,Rsource,w)
inverse_norm2=np.einsum("ij,jk,ik->i",K,Rcamera,K)
rho=np.sqrt(inverse_norm2/source_norm2)
gain=np.sqrt(source_norm2/inverse_norm2)
K*=gain[:,None]
source_mean_vector=np.kron(mean,maskmean)
camera_mean_vector=np.kron(camera_mean,maskmean)
bias=D["conv1_b"]+w@source_mean_vector-K@camera_mean_vector

answer={k:np.array(D[k],dtype=np.float64,copy=True) for k in names}
answer["conv1_w"]=K.reshape(32,3,3,5)
answer["conv1_b"]=bias
np.savez("/work/answer.npz",**answer)
np.savez("/work/design_diagnostics.npz",coefficients=coeff,mean=mean,
         camera_mean=camera_mean,slopes=slopes,beta_shapes=beta_shapes,
         response_residual_variance=residuals,sensor_response_variance=sensor_variances,
         rho=rho,gain=gain,Rsource=Rsource,Rcamera=Rcamera,Rcross=Rcross)

print("Design: boundary-aware, noise-regularized coefficient inverse with metric norm preservation.")
print("weight-derived mean RGB:",.5+mean/4)
print("positive covariance coefficients:\n",coeff)
print("folded-scale residual RMS:",np.sqrt(np.mean((source_norm2-1)**2)))
print("camera forward slopes:",slopes)
print("coefficient correlations:",rho)
print("normalization gains:",gain)
print("camera coefficient-system condition:",np.linalg.cond(Rcamera))
print("new conv1 weight norm:",np.linalg.norm(K),"largest coefficient:",np.max(np.abs(K)))
print("new conv1 bias range:",(bias.min(),bias.max()))
print("unchanged later arrays:",[k for k in names if k not in ("conv1_w","conv1_b")
      and np.array_equal(answer[k],D[k])])
print("saved /work/answer.npz")
