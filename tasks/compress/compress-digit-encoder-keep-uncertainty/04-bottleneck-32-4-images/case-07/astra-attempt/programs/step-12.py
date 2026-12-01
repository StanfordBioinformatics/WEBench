# WHY: Analyze returned calibration outputs and algebraic weight errors for the already-built candidates.
import numpy as np
from scipy.linalg import eigh
z=np.load('/work/source_weights.npz'); q=np.load('/work/design_metrics.npz')
p=np.load('/work/pass_4.npz'); p1=np.load('/work/pass_1.npz')
x=z['X_cal']; t=p1['source__outputs']; td=p1['source__decoded']
for name in ['arc_exactmean','bias_arc','bias_hybrid']:
    s=p[name+'__outputs']; dec=p[name+'__decoded']
    K=np.sum(np.expm1(t[:,8:]-s[:,8:])+(s[:,:8]-t[:,:8])**2*np.exp(-s[:,8:])+s[:,8:]-t[:,8:],axis=1)/16
    delta=np.sum((x-dec)**2-(x-td)**2,axis=1)
    print(name,'cal KL:',K,'mean:',K.mean(),'deterministic recon delta:',delta)
w=z['W']; head=z['M'].T@z['M']+z['L'].T@z['L']
C=q['Carc']; G=w@C@w.T; ns=np.sqrt(np.diag(G))
H0=head*(.25+np.arcsin(np.clip(G/np.outer(ns,ns),-1,1))/(2*np.pi))+1e-5*np.eye(128)
Hg=np.load('/work/bias_arc_metric.npy')
for name in ['arc_kernel','hybrid_kernel','bias_arc','bias_hybrid','arc_full','arc_strong','arc_exactmean']:
    f=np.load('/work/'+name+'.npz'); E=w-f['U']@f['V']
    print(name,'arc zero-kernel weight error',np.sum((H0@E@C)*E),
          'arc bias-kernel weight error',np.sum((Hg@E@C)*E))
