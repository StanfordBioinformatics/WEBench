# WHY: Derive a downstream weight metric from analytic coefficient moments and fixed fc2 weights, not network outputs.
from pathlib import Path
p=Path('/work/padded_decompose.py')
s=p.read_text()
s=s.replace("self.total=0.\n", "self.total=0.\n        self.source_cov=np.zeros((128,128))\n")
s=s.replace("self.total+=wt*(np.trace(self.H@K@self.H.T)+th@th)",
            "self.total+=wt*(np.trace(self.H@K@self.H.T)+th@th)\n                self.source_cov+=wt*(self.F@K@self.F.T+np.outer(tf,tf))")
s=s.replace("self.total-=self.meanTH@self.meanTH",
            "self.total-=self.meanTH@self.meanTH\n        self.source_cov-=np.outer(self.meanTF,self.meanTF)")
p.write_text(s)
import sys,numpy as np
sys.path.insert(0,'/work')
from padded_decompose import PaddedDecomposer
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss
obj=PaddedDecomposer()
D=np.load('/work/source_weights.npz')
cov=obj.source_cov
mu=obj.meanTF+D['fc1_b']
sd=np.sqrt(np.diag(cov))
t=mu/sd
corr=np.clip(cov/np.outer(sd,sd),-.999999,.999999)
prob=ndtr(t)
nodes,weights=leggauss(80)
joint=np.outer(prob,prob)
ti=t[:,None]; tj=t[None,:]
for x,w in zip(nodes,weights):
    r=corr*(x+1)/2
    v=1-r*r
    joint+=w*corr/2*np.exp(-(ti*ti-2*r*ti*tj+tj*tj)/(2*v))/(2*np.pi*np.sqrt(v))
np.fill_diagonal(joint,prob)
C=D['fc2_w'].astype(float)
C-=C.mean(0,keepdims=True)
metric=(C.T@C)*joint
# Half of the metric is purely diagonal, limiting reliance on the Gaussian gate approximation.
metric=.5*metric+.5*np.diag(np.diag(metric))
metric*=128/np.trace(metric)
ev,Q=np.linalg.eigh(metric)
transform=np.sqrt(ev)[:,None]*Q.T
inverse=Q/np.sqrt(ev)[None,:]
print('analytic fc1 threshold quantiles',np.quantile(t,[0,.1,.5,.9,1]))
print('metric eigenvalue range',ev.min(),ev.max())
print('metric diagonal range',np.diag(metric).min(),np.diag(metric).max())
print('weighted coefficient energy',np.trace(metric@cov))
np.savez('/work/downstream_metric.npz',transform=transform,inverse=inverse,metric=metric)
# Extend the decomposer to use either the old diagonal metric or the new full weight metric.
s=p.read_text()
s=s.replace("alternative_weight=.2):","alternative_weight=.2,downstream_metric=False):")
s=s.replace("mix=np.load('/work/scale_mixture.npz')['scales']",
"""self.inverse_transform=None
        if downstream_metric:
            metric=np.load('/work/downstream_metric.npz')
            self.H=metric['transform']@self.F
            self.inverse_transform=metric['inverse']
        mix=np.load('/work/scale_mixture.npz')['scales']""")
s=s.replace("Fnew=D/self.ow[:,None]",
            "Fnew=D/self.ow[:,None] if self.inverse_transform is None else self.inverse_transform@D")
p.write_text(s)
