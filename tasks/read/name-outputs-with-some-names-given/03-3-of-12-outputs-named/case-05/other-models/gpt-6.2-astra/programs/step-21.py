# WHY: Compare signed mass and magnitude of class-associated kernel coefficients at each vertical offset of conv6, as evidence for off-center localization.
exec(open('/work/rw.py').read());exec(open('/work/inv.py').read());exec(open('/work/att.py').read());exec(open('/work/fold.py').read())
np.set_printoptions(precision=2,suppress=True,linewidth=145)
v=poolseed(bank(W,.12),W,pre=.2,ac=0)
q=np.maximum(0,v)+.2*np.minimum(0,v)
q-=q.mean(0)
k=W['conv6_w'][:,:,:,0]
m,_=estmean(W,6,.4)
print('vertical offset DC masses of selected class kernels (scaled to RMS one over this array)')
mass=np.einsum('uc,cid,i->ud',q,k,m)
print(mass/(mass**2).mean()**.5)
x=np.einsum('uc,cid->udi',q,k)
print('magnitude by offset (normalized within unit)')
T=(x**2).mean(-1)**.5
print(T/T.mean(1,keepdims=True))
print('most specific filters: individual DC masses by offset, RMS-normalized')
a=np.load('/work/ch6.npz');v=a['v']
for u in [2,3,4,5,10,11]:
 p=v[u]-.7*np.max(np.delete(v,u,axis=0),axis=0)
 ix=p.argsort()[-3:][::-1]
 T=np.einsum('cid,i->cd',k[ix],m)
 print(u,ix,'\n', T/(T**2).mean(1,keepdims=True)**.5)
