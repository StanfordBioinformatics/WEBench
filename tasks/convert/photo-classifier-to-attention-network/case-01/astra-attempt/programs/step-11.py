# WHY: Compute fixed algebraic rectifier surrogates from weight-derived centering vectors and weight Gram matrices.
import numpy as np
from scipy.special import ndtr
from scipy.optimize import brentq
w=np.load('/work/source_weights.npz'); c=np.load('/work/centers_finite.npz')
A=np.load('/work/finite_dc.npz'); old=np.load('/work/derived.npz')
phi=lambda z: np.exp(-.5*z*z)/np.sqrt(2*np.pi)
def scale_for_mean(mu,m):
    if m<=max(mu,0)+1e-5:
        return max(.03,.15*abs(mu))
    def f(s):
        z=mu/s
        return s*phi(z)+mu*ndtr(z)-m
    return brentq(f,1e-5,max(10,5*m+5*abs(mu)))
mu4=c['c3']+A['A4']@c['c3']+w['conv4_b']
sd4=np.array([scale_for_mean(x,y) for x,y in zip(mu4,c['c4'])])
gate4=np.clip(ndtr(mu4/sd4),.55,.98)
print('residual block slope quantiles',np.quantile(gate4,[0,.1,.25,.5,.75,.9,1]),'mean',gate4.mean())
mu2=A['A2']@c['c1']+w['conv2_b']
sd2=np.array([scale_for_mean(x,y) for x,y in zip(mu2,c['c2'])])
gate2=ndtr(mu2/sd2)
mu5=A['A5']@c['c4']+w['conv5_b']
sd5=np.array([scale_for_mean(x,y) for x,y in zip(mu5,c['c5'])])
gate5=ndtr(mu5/sd5)
mu6=A['A6']@c['c5']+w['conv6_b']
g6=old['gamma6']/np.sqrt(np.mean(old['gamma6']**2))
g6*=1.0
gate6=ndtr(mu6/g6)
m6=g6*phi(mu6/g6)+mu6*gate6
# Parameter-Gram metric for the head, including its off-diagonal geometry.
F=w['conv6_w'].reshape(128,-1)
F=F/np.linalg.norm(F,axis=1)[:,None]
corr=F@F.T
cov6=(g6[:,None]*g6[None,:])*(.25*corr+(.25-1/(2*np.pi))*np.eye(128))
hm=w['fc1_w']@m6+w['fc1_b']
hs=np.sqrt(np.maximum(np.einsum('ij,jk,ik->i',w['fc1_w'],cov6,w['fc1_w']),1e-6))
hg=ndtr(hm/hs)
print('layer 2/5/6 slope means',gate2.mean(),gate5.mean(),gate6.mean())
print('head slopes old/new means',old['headgate'].mean(),hg.mean())
print('head gate change RMS',np.sqrt(np.mean((hg-old['headgate'])**2)))
np.savez('/work/slopes.npz',gate2=gate2,gate3=np.full(96,.82),gate4=gate4,
         gate5=gate5,gate6=gate6,headgate=hg,center6=m6,
         gamma2=sd2,gamma4=sd4,gamma5=sd5,gamma6=g6,
         head_mean=hm,head_sd=hs,mu2=mu2,mu5=mu5,mu6=mu6)
