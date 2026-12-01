# WHY: Analyze spectra and current operator errors under PSD metrics derived entirely from weights.
import numpy as np
from scipy.linalg import eigh
F=np.load('/work/two_stage_factors.npz')
C=np.load('/work/centering_proxy.npz')
T=np.load('/work/two_stage_objective.npz')
out={}
for block,(name,ni,no) in enumerate([('CU',27,16),('CL',16,20)]):
    M=C[name]; ev,vec=eigh(M)
    order=np.argsort(ev)[::-1]; ev=np.maximum(ev[order],0); vec=vec[:,order]
    print(name,'trace',np.sum(ev),'energy',
          [(r,round(float(sum(ev[:r])/sum(ev)),4)) for r in [16,32,64,96,128,192,256,384]])
    nr=128 if block==0 else 96
    L=vec[:,:nr]*np.sqrt(ev[:nr])
    target=T['Te' if block==0 else 'Tl'].reshape(64,64,no,ni).transpose(0,2,1,3).reshape(64*no,64*ni)
    coef=F['Ce' if block==0 else 'Cl']
    a=F['A'][4*block:4*block+4]
    pred=coef[0][None,None]*np.eye(64)[:,:,None,None]+np.einsum('hpq,hab->pqab',a,coef[1:])
    pred=pred.transpose(0,2,1,3).reshape(64*no,64*ni)
    print(name,'full metric relative weight error',
          np.sum(((pred-target)@M)*(pred-target))/np.sum((target@M)*target))
    print(name,'rank-metric relative weight error',
          np.linalg.norm((pred-target)@L)**2/np.linalg.norm(target@L)**2)
    out[f'L{block}']=L
    out[f'metric_scale{block}']=np.array(np.trace(M)/M.shape[0])
np.savez('/work/metric_factors.npz',**out)
