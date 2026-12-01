# WHY: Examine first-layer spatial weight components along the camera channels, and the variation of the camera's differential gains over its range.
import sys,numpy as np;sys.path.insert(0,'/work')
import metric as m,first as f,detail as d
M=m.setup(W,False); c=f.build(W,.78,.34,False); wp,bp,g=d.finish1(c)
k,a,nl,nv=c['params'];V=wp.reshape(32,3,15)
ac=(V-V.mean(axis=-1,keepdims=True))*(k*m.cmix.sum(axis=1))[:,:,None]
print('fraction of AC weight norm across camera channels for detail filters')
print(np.round((np.sum(ac**2,axis=2)/np.sum(ac**2,axis=(1,2))[:,None])[[0,3,5,10,12,20,25,28]],2))
print('local response slopes over normalized pre-gamma brightness')
L=np.array([.01,.10,.2,.4,.6,.8,.99])
der=m.gamma[None,:]*(1+np.outer(2*L-1,m.cmix.sum(axis=1)))**(m.gamma[None,:]-1)
sig=np.sqrt(16*(m.noise[0]**2+m.noise[1]**2*(.5+.5*np.outer(2*L-1,m.cmix.sum(axis=1)))))
print(np.c_[L,der,sig*der].round(3))
