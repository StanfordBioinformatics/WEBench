# WHY: Derive an affine camera inverse from weight-derived centering and analytic
# scalar camera moments. This evaluates no classifier and uses no example images.
import numpy as np
from scipy.special import roots_jacobi
D=np.load('/work/source_arrays.npz')
S=np.load('/work/blur_operator_analysis.npz')
A=D['cam_gain'][0]*D['cam_mix']
gamma=D['cam_gamma']; r=A.sum(1)
dc=D['conv1_w'].sum((2,3))
coef=np.linalg.lstsq(np.column_stack([-dc,np.ones(32)]),
                     D['conv1_b'],rcond=None)[0]
mu=coef[:3]
C=.9*np.ones((3,3))+.1*np.eye(3)
B=S['B']; N=len(B)
dd=np.arange(N)[:,None]-np.arange(N)[None,:]
blur_variance_ratio=0.
for ell in S['scales']:
    K=np.exp(-.5*(dd/ell)**2)
    # Average diagonal of the 2-D separable blurred covariance operator.
    q=np.trace(B@K@B.T)/N
    blur_variance_ratio+=q*q/len(S['scales'])
m=A@mu
var=blur_variance_ratio*np.diag(A@C@A.T)
mean01=.5+m/(4*r)
var01=var/(16*r*r)
concentration=mean01*(1-mean01)/var01-1
alpha=mean01*concentration
beta=(1-mean01)*concentration
scale=[]; offset=[]; tangent=[]; remainder=[]
for c in range(3):
    # Jacobi quadrature integrates the analytic beta-weighted power law.
    t,wt=roots_jacobi(128,beta[c]-1,alpha[c]-1)
    wt/=wt.sum()
    z=2*r[c]*t
    f=2*((1+z/2)**gamma[c]-1)
    mf=np.dot(wt,f)
    slope=np.dot(wt,(z-m[c])*(f-mf))/var[c]
    a=1/slope
    d=m[c]-a*mf
    scale.append(a); offset.append(d)
    tangent.append((1+m[c]/2)**(1-gamma[c])/gamma[c])
    remainder.append(np.sqrt(np.dot(wt,(a*f+d-z)**2)))
scale=np.array(scale); offset=np.array(offset)
print("Weight-derived standardized RGB center",mu)
print("Blurred/unblurred smoothness-model variance",blur_variance_ratio)
print("Camera scalar means",m,"variances",var)
print("Analytic beta exponents",alpha,beta)
print("Inverse scales",scale,"offsets",offset)
print("Tangent inverse scales at inferred center",tangent)
print("Camera-only scalar approximation RMS",remainder)
print("Photograph-space affine offset",np.linalg.solve(A,offset))
np.savez('/work/analytic_colour_inverse.npz',
         matrix=np.linalg.solve(A,np.diag(scale)),
         offset=np.linalg.solve(A,offset),
         scale=scale,scalar_offset=offset,mu=mu,
         blur_variance_ratio=blur_variance_ratio)
