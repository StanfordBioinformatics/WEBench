# WHY: Compare DC transfer, noise gain and curvature sensitivity of the linear camera/filter composition against the source kernels (weights only).
import sys,numpy as np;sys.path.insert(0,'/work')
import metric as m,first as f
m.setup(W,False);c=f.build(W,.65,report=False)
wp=c['wp'].reshape(32,3,15); D0=m.d; D1=wp.sum(axis=-1)
k,a,nl,nv=c['params']; De=(D1*k)@m.cmix
noise_norm=((wp**2*nv[:,:,None]).sum(axis=(1,2)))**.5
NL=(D1*nl).sum(axis=1)
M=m.colour
size=lambda x: np.sqrt(np.einsum('ic,cd,id->i',x,M,x))
print('     dclum(original)  dclum(restored)  DCnorm-ratio  DCinaccuracy  noise-norm curvature(signed) fullratio')
print(np.round(np.c_[D0.sum(axis=1),De.sum(axis=1),size(De)/size(D0),size(De-D0),noise_norm,NL,c['ny']/c['n0']],3))
# compare weight angular similarity of filters in PSD metric
Sxx=f.fl(m.Sxx)
w=m.w.reshape(32,45)
dot=w@Sxx@w.T
d=np.sqrt(dot.diagonal())
cos=dot/(d[:,None]*d[None,:])
ii=np.argsort(-cos,axis=1)[:,1]
print('closest directions per filter')
print(np.array([np.arange(32),ii,np.round(cos[np.arange(32),ii],2)]).T)
