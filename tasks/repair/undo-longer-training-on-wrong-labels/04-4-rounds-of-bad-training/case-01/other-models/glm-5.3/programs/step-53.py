# WHY: Final boost-grid: evaluate the predicted repair (W_all) with constant-term scaling fa in
# {1.0,1.1,1.2} on the broad battery and the real-like subset, pick the best, then build the final
# answer file (fc2-only edit: U1=0, U2=I, V2=[dC|dc]) and run CHECK.
import numpy as np, time, pickle
np.set_printoptions(precision=3, suppress=True, linewidth=200)
import sys; sys.path.insert(0,'/work')
from rep import CATG,BUL,HND,SUPC,SUPD
Wg=globals()['W']; Rl={k:np.asarray(Wg[k]) for k in Wg.keys()}
t00=time.time()
cases=pickle.load(open('/work/broad.pkl','rb'))
def fitW(cs,lam=0.5):
    Xa=np.vstack([k['XA'] for k in cs]); Ya=np.vstack([k['co'] for k in cs])
    mu=Xa.mean(0); sdv=Xa.std(0)+1e-9
    Xas=(Xa-mu)/sdv
    W=np.linalg.solve(Xas.T@Xas+lam*np.eye(Xas.shape[1]),Xas.T@Ya)
    return W,mu,sdv
W_all,mu_all,sd_all=fitW(cases)
sub=[i for i,c in enumerate(cases) if 1.0<=c['obs']['refc']<=1.4 and 0.85<=c['obs']['Pc']/c['obs']['P']<=1.1 and 0.7<=c['obs']['Sc']/c['obs']['P']<=0.95]
def evalcase(c,coef):
    dirs=c['dirs']
    Cr=c['C2'].copy(); cr=c['c2']+coef[:,0]
    for k,d in enumerate(dirs): Cr=Cr+np.outer(coef[:,1+k],d)
    pn=np.argmax(np.maximum(c['Gt']@c['A2'].T+c['a2'],0)@Cr.T+cr,axis=1)
    d=(pn==c['Yt']).astype(float)-(c['ph']==c['Yt']).astype(float)
    m1=d.mean()*100; s1=d.std(ddof=1); l1=m1-1.96*s1/np.sqrt(len(d))
    h=c['hndx']
    d2=d[h]; m2=d2.mean()*100; s2=d2.std(ddof=1); l2=m2-1.96*s2/np.sqrt(len(d2))
    return l1,l2
for fa in [1.0,1.1,1.2,1.3]:
    np1=0; np2=0; margins=[]
    np1s=0
    for i,c in enumerate(cases):
        coef=((c['XA']-mu_all)/sd_all)@W_all
        coef[:,0]*=fa
        l1,l2=evalcase(c,coef)
        ok=(l1>=-8)and(l2>=-8); np1+=ok; margins.append(min(l1,l2))
        if i in sub: np1s+=ok
    print('fa=%.1f: all pass %d/%d  real-like pass %d/%d  mean margin %.2f'%(fa,np1,len(cases),np1s,len(sub),np.mean(margins)))
# choose fa
fa=1.1
F=pickle.load(open('/work/final_coef.pkl','rb'))
coefr=F['c_avg'].copy()
coefr[:,0]*=fa
dirs=F['dirs']; nd=F['nd']
Crw=np.asarray(Rl['fc2_w'],dtype=np.float64).copy()
crr=np.asarray(Rl['fc2_b'],dtype=np.float64).copy()
ar=np.asarray(Rl['fc1_b'],dtype=np.float64)
dC=np.zeros((12,128)); dc=np.zeros(12)
for k,d in enumerate(dirs):
    dC+=np.outer(coefr[:,1+k],np.asarray(d,dtype=np.float64))
dc=coefr[:,0]
print('\nfinal dc:',dc.round(3))
print('final dC row norms:',np.linalg.norm(dC,axis=1).round(3))
# build answer
U1=np.zeros((128,12)); V1=np.zeros((12,129))
U2=np.eye(12); V2=np.hstack([dC,dc[:,None]])
assert np.all(np.isfinite(V2)) and np.abs(V2).max()<1e6
np.savez('/work/answer.npz',U1=U1,V1=V1,U2=U2,V2=V2)
z=np.load('/work/answer.npz')
print('saved answer: shapes',z['U1'].shape,z['V1'].shape,z['U2'].shape,z['V2'].shape,
      'max|V2|=%.3f'%np.abs(z['V2']).max())
# sanity: reproduce repaired fc2
Crep=Crw+U2@V2[:,:128]; crep=crr+U2@V2[:,128]
print('check dC match:',np.abs(Crep-(Crw+dC)).max(),' dc match:',np.abs(crep-(crr+dc)).max())
print('repaired fc2_b:',crep.round(3))
print('repaired fc2 row norms:',np.linalg.norm(Crep,axis=1).round(2))
print('total %.1f s'%(time.time()-t00))
