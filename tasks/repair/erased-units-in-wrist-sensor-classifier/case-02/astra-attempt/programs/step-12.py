# WHY: Search initialization remnants and cross-validate low-dimensional weight-descriptor mappings.
import numpy as np, itertools, time, scipy.linalg as la, json
z=np.load('/work/source_weights.npz')
A,B,C,D=[z[k] for k in ['W1','W2','W3','W4']]
a,b,c,d=[z[k] for k in ['b1','b2','b3','b4']]
lost=z['lost_units'].astype(int);keep=np.setdiff1d(np.arange(16),lost)
q=np.rint((C[214]+.25)*2**25).astype(np.uint32)
off=36176+214*16
t=time.time();found=[]
for seed in itertools.chain(range(200000,1000000),range(20200000,20270000)):
    s=np.random.RandomState(seed).randint(0,2**32,size=off+16,dtype=np.uint32)&0xffffff
    if np.array_equal(s[off:off+16],q):
        found.append((seed,off,214));break
print('expanded seed search',found,'seconds',round(time.time()-t,2))
if found:np.save('/work/init_seed.npy',np.array(found))
Q,_=la.qr(np.column_stack([a,np.ones(320),A[:,:48].sum(1),A[:,48:].sum(1)]),mode='economic')
T=np.column_stack([B@Q,b])
F=np.column_stack([C.T@c,C.sum(0),np.linalg.norm(C,axis=0),
                  C.T@(D.T@d),C.T@(c*c),C.T@np.abs(c),
                  np.sum(abs(C),0),np.max(C,0),np.min(C,0)])
names=['Cbias','Csum','Cnorm','Cb4path','Cbias2','Cabsbias','Cabs','Cmax','Cmin']
res=[]
for size in [1,2,3]:
 for cols in itertools.combinations(range(F.shape[1]),size):
  for ridge in [0,1,4,16]:
   P=[]
   for j in keep:
    tr=keep[keep!=j];X=F[np.ix_(tr,cols)]
    mu=X.mean(0); sd=X.std(0)
    X=(X-mu)/sd; y=T[tr];ym=y.mean(0)
    co=la.solve(X.T@X+ridge*np.eye(size),X.T@(y-ym),assume_a='pos')
    P.append(((F[j,list(cols)]-mu)/sd)@co+ym)
   P=np.array(P)
   errs=np.mean((P-T[keep])**2,axis=0)/np.mean(T[keep]**2,axis=0)
   res.append((errs.tolist(),list(cols),ridge))
for k,name in enumerate(['b1 projection','constant projection','HR projection','steps projection','b2']):
 print('best',name)
 for err,cols,r in sorted(res,key=lambda x:x[0][k])[:5]:
    X=F[np.ix_(keep,cols)];mu=X.mean(0);sd=X.std(0);X=(X-mu)/sd
    ym=T[keep].mean(0)
    co=la.solve(X.T@X+r*np.eye(len(cols)),X.T@(T[keep]-ym),assume_a='pos')
    pred=((F[np.ix_(lost,cols)]-mu)/sd)@co+ym
    print(round(err[k],4),[names[i] for i in cols],r,'missing',np.round(pred[:,k],3))
print('b1 vs surviving B^T b2',np.corrcoef(a,B[keep].T@b[keep])[0,1])
with open('/work/descriptor_results.json','w') as f:json.dump(res,f)
np.savez('/work/descriptor_features.npz',Q=Q,F=F,T=T)
