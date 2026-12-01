# WHY: Write the 44-unit GRU from the reduced linearization and the two preserved nonlinear blocks; generate independent validation inputs.
exec(open('/work/m.py').read())
pr=np.load('/work/proj.npz')
A,U,d,H,c=[pr[k] for k in ('A','U','d','H','c')]
off=c-H@d
s=1.e-5
Wi=np.zeros((3,44,8)); Wh=np.zeros((3,44,44)); bi=np.zeros((3,44)); bh=bi.copy()
V=np.zeros((8,44)); bias=np.zeros(8)
# Fixed r=z=.5: linearization has transition .5 I + .25 Wh_n.
Wh[2,:12,:12]=4*A-2*np.eye(12)
Wi[2,:12]=2*s*U
bi[2,:12]=2*s*((np.eye(12)-A)@d)
for j,p in enumerate('AB'):
 q=split(W,p)
 N=q['N']; part=slice(12+16*j,28+16*j); outs=slice(4*j,4*j+4)
 rr=np.arange(52*j,52*j+4)
 V[outs,:12]=H[rr]/s
 V[outs,part]=q['V'][:,N]
 bias[outs]=q['c']+off[rr]
 for g in range(3):
  rows=rr[0]+4+16*g+np.arange(16)
  Wi[g,part]=q['I'][g,N]
  Wh[g,part,:12]=H[rows]/s
  Wh[g,part,part]=q['H'][g][np.ix_(N,N)]
  bi[g,part]=q['b'][g,N]
  bh[g,part]=q['d'][g,N]+off[rows]
ans=dict(W_ih=Wi.reshape(132,8),W_hh=Wh.reshape(132,44),b_ih=bi.ravel(),b_hh=bh.ravel(),V=V,c=bias)
print('max magnitude',max(np.max(abs(v)) for v in ans.values()),'params',sum(v.size for v in ans.values()))
np.savez('/work/answer.npz',**ans)
# Input generation only; all network evaluation will use EXECUTE.
rng=np.random.default_rng(458107)
def gen(n,T=256):
 x=np.zeros((n,T,8),dtype=np.int16)
 for a in x:
  for j in range(3):
   t=0
   while t<T:
    l=int(rng.integers(8,49))
    a[t:t+l,j]=rng.integers(-64,65)
    t+=l
  for j in range(3,6):
   amp=int(rng.integers(16,65))
   a[:,j]=rng.integers(-amp,amp+1,T)
  t=0
  while t<T:
   if rng.random()<1/24:
    l=int(rng.integers(1,4))
    amp=int(rng.integers(32,65))*rng.choice([-1,1])
    a[t:t+l,6]=amp; a[t:t+l,7]=amp*rng.choice([1,1,-1,0])
    t+=l
   else: t+=1
 return x.astype(np.float64)/64
for i in range(4):
 np.save('/work/val%d.npy'%i,gen(16))
