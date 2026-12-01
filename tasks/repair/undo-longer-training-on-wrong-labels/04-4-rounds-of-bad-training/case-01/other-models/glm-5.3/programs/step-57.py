# WHY: Transfer test: evaluate (a) broad-battery-fit predictions, (b) focused-LOO predictions, and
# (c) their average, on the 31 focused (real-like) cases with exact gates. This decides which fit
# to trust for the real net.
import numpy as np, time, pickle
np.set_printoptions(precision=3, suppress=True, linewidth=200)
import sys; sys.path.insert(0,'/work')
from rep import CATG,BUL,HND,SUPC,SUPD
t00=time.time()
broad=pickle.load(open('/work/broad.pkl','rb'))
foc=pickle.load(open('/work/focused.pkl','rb'))
def fitW(cs,lam=1.0):
    Xa=np.vstack([k['XA'] for k in cs]); Ya=np.vstack([k['co'] for k in cs])
    mu=Xa.mean(0); sdv=Xa.std(0)+1e-9
    Xas=(Xa-mu)/sdv
    W=np.linalg.solve(Xas.T@Xas+lam*np.eye(Xas.shape[1]),Xas.T@Ya)
    return W,mu,sdv
def evalcase(c,coef):
    dirs=c['dirs']
    Cr=c['C2'].copy(); cr=c['c2']+coef[:,0]
    for k,d in enumerate(dirs): Cr=Cr+np.outer(coef[:,1+k],d)
    pn=np.argmax(np.maximum(c['Gt']@c['A2'].T+c['a2'],0)@Cr.T+cr,axis=1)
    d=(pn==c['Yt']).astype(float)-(c['ph']==c['Yt']).astype(float)
    m1=d.mean()*100; l1=m1-1.96*d.std(ddof=1)/np.sqrt(len(d))
    h=c['hndx']
    d2=d[h]; m2=d2.mean()*100; l2=m2-1.96*d2.std(ddof=1)/np.sqrt(len(d2))
    return l1,l2
Wb,mub,sdb=fitW(broad)
# (a) broad fit on focused cases
resA=[]
for c in foc:
    coef=((c['XA']-mub)/sdb)@Wb
    l1,l2=evalcase(c,coef); resA.append((l1,l2))
# (b) focused LOO
resB=[]
for i,c in enumerate(foc):
    tr=[foc[k] for k in range(len(foc)) if k!=i]
    Wf,muf,sdf=fitW(tr)
    coef=((c['XA']-muf)/sdf)@Wf
    l1,l2=evalcase(c,coef); resB.append((l1,l2))
# (c) average of broad and focused-LOO predictions
resC=[]
for i,c in enumerate(foc):
    cb=((c['XA']-mub)/sdb)@Wb
    tr=[foc[k] for k in range(len(foc)) if k!=i]
    Wf,muf,sdf=fitW(tr)
    cf=((c['XA']-muf)/sdf)@Wf
    l1,l2=evalcase(c,(cb+cf)/2); resC.append((l1,l2))
for nm,res in [('broad-fit',resA),('foc-LOO',resB),('avg',resC)]:
    npass=sum(1 for l1,l2 in res if l1>=-8 and l2>=-8)
    mg=[min(l1,l2) for l1,l2 in res]
    print('%-10s: PASS %d/%d  mean margin %.2f  worst %.2f  #below-8: %s'%(nm,npass,len(res),np.mean(mg),min(mg),[round(m,1) for m in sorted(mg)[:6]]))
# also: broad-fit constants scaled fa=1.1
resD=[]
for c in foc:
    coef=((c['XA']-mub)/sdb)@Wb; coef=coef.copy(); coef[:,0]*=1.1
    l1,l2=evalcase(c,coef); resD.append((l1,l2))
npass=sum(1 for l1,l2 in resD if l1>=-8 and l2>=-8)
print('broad-fit fa=1.1: PASS %d/%d mean margin %.2f'%(npass,len(resD),np.mean([min(a,b) for a,b in resD])))
print('total %.1f s'%(time.time()-t00))
