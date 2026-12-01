# WHY: Write the analytically specified calibrated network, including uncertainty smoothing.
# The covariance integral below uses weights and Gaussian moments only, not specific-input activations.
import numpy as np
from numpy.polynomial.legendre import leggauss
s=dict(np.load('/work/source.npz'))
m=np.load('/work/correction_moments.npz')
W1=s['W1']; W2=s['W2']; V=m['Vz']
T=W1@W1.T
U=W1@V@W1.T
k=np.pi/2
den1=np.sqrt(1+k*np.diag(T))
den=den1[:,None]*den1[None,:]
rho_total=k*T/den
rho_mean=k*(T-U)/den
threshold=np.sqrt(k)*s['b1']/den1
# Plackett's identity integrates the difference of bivariate-normal CDFs.
# This includes the first-layer biases in the probit-surrogate residual covariance.
nodes,weights=leggauss(48)
mid=(rho_total+rho_mean)/2
half=(rho_total-rho_mean)/2
a=threshold[:,None]; b=threshold[None,:]
integral=np.zeros_like(T)
for node,weight in zip(nodes,weights):
    rho=mid+half*node
    one_minus=1-rho*rho
    density=np.exp(-(a*a-2*rho*a*b+b*b)/(2*one_minus))/(2*np.pi*np.sqrt(one_minus))
    integral+=weight*density
Hres=4*half*integral
Hres=(Hres+Hres.T)/2
assert np.linalg.eigvalsh(Hres).min()>-1e-9
scale1=1/np.sqrt(1+k*np.diag(U))
variance2=np.diag(W2@Hres@W2.T)
assert variance2.min()>-1e-9
scale2=1/np.sqrt(1+k*np.maximum(variance2,0))
answer={
    'mu':m['mean'],
    'P':s['P']@m['B'],
    'W1':scale1[:,None]*W1,
    'b1':scale1*s['b1'],
    'W2':scale2[:,None]*W2,
    'b2':scale2*s['b2'],
    'W3':s['W3'],
    'b3':s['b3'],
}
answer={key:np.asarray(value,dtype=np.float64) for key,value in answer.items()}
for key,value in answer.items():
    assert np.all(np.isfinite(value)) and np.max(np.abs(value))<=1e6
np.savez('/work/answer.npz',**answer)
np.savez('/work/final_design_stats.npz',scale1=scale1,scale2=scale2,Hres=Hres)
print('Saved /work/answer.npz')
print('Model-based mean residual whitened variance',np.trace(V)/12)
print('First-layer scales min/median/max',np.min(scale1),np.median(scale1),np.max(scale1))
print('Second-layer scales min/median/max',np.min(scale2),np.median(scale2),np.max(scale2))
print('Maximum absolute submitted entry',max(np.max(np.abs(a)) for a in answer.values()))
print('No network evaluations or accuracy tests performed.')
