# WHY: Final model fitting: load the 88-case broad battery; identify the real-like subset; fit
# three regressions (all cases, real-like only, proximity-weighted); evaluate real-like LOO pass
# rates; predict the real net's repair coefficients with each fit and compare stability; save the
# final (averaged) coefficients.
import numpy as np, time, pickle
np.set_printoptions(precision=3, suppress=True, linewidth=200)
import sys; sys.path.insert(0,'/work')
from rep import CATG,BUL,HND,SUPC,SUPD
Wg=globals()['W']; Rl={k:np.asarray(Wg[k]) for k in Wg.keys()}
t00=time.time()
cases=pickle.load(open('/work/broad.pkl','rb'))
print('loaded %d cases'%len(cases))
def fitW(cs,lam=0.5):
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
    m1=d.mean()*100; s1=d.std(ddof=1); l1=m1-1.96*s1/np.sqrt(len(d))
    h=c['hndx']
    d2=d[h]; m2=d2.mean()*100; s2=d2.std(ddof=1); l2=m2-1.96*s2/np.sqrt(len(d2))
    return m1,l1,m2,l2
# real-like subset
sub=[i for i,c in enumerate(cases) if 1.0<=c['obs']['refc']<=1.4 and 0.85<=c['obs']['Pc']/c['obs']['P']<=1.1 and 0.7<=c['obs']['Sc']/c['obs']['P']<=0.95]
print('real-like subset: %d'%len(sub))
# LOO within real-like subset
npass=0; margins=[]
for i in sub:
    tr=[cases[k] for k in sub if k!=i]
    W,mu,sdv=fitW(tr)
    coefp=((cases[i]['XA']-mu)/sdv)@W
    m1,l1,m2,l2=evalcase(cases[i],coefp)
    ok=(l1>=-8)and(l2>=-8); npass+=ok; margins.append(min(l1,l2))
print('real-like LOO PASS: %d/%d mean margin %.2f worst %.2f'%(npass,len(sub),np.mean(margins),min(margins)))
# also evaluate W_all on the real-like subset (in-sample but useful)
W_all,mu_all,sd_all=fitW(cases)
npass=0
for i in sub:
    coefp=((cases[i]['XA']-mu_all)/sd_all)@W_all
    m1,l1,m2,l2=evalcase(cases[i],coefp)
    npass+=(l1>=-8)and(l2>=-8)
print('W_all in-sample on real-like: %d/%d'%(npass,len(sub)))
# fits
W_rl,mu_rl,sd_rl=fitW([cases[k] for k in sub])
# proximity-weighted fit: weight real-like cases x4
Xa=[];Ya=[]
for i,c in enumerate(cases):
    wts=4 if i in sub else 1
    for _ in range(wts):
        Xa.append(c['XA']); Ya.append(c['co'])
Xa=np.vstack(Xa); Ya=np.vstack(Ya)
mu=Xa.mean(0); sdv=Xa.std(0)+1e-9
Xas=(Xa-mu)/sdv
W_bw=np.linalg.solve(Xas.T@Xas+0.5*np.eye(Xas.shape[1]),Xas.T@Ya)
# real-net features
def grpind(j):
    return (float(j==0), float(j in SUPC), float(j in HND), float(j in SUPD), float(j==11))
def featsA(obs,j,nd):
    g=grpind(j); cat=g[0]+g[1]; dog=g[3]+g[4]
    f=[1.0, obs['tau_c'][j], obs['tau_d'][j], obs['bd'][j], obs['rown'][j],
       g[0],g[1],g[2],g[3],g[4],
       obs['tau_c'][j]*cat, obs['tau_d'][j]*dog, obs['bd'][j]*cat, obs['bd'][j]*dog,
       obs['refc'], obs['refd'], obs['an'], obs['rown'].mean(), obs['tc'], obs['td'],
       obs['P'], obs['Pc'], obs['Pd'], obs['Sc'], obs['Sd']]
    for k in range(2,nd): f.append(obs['taux'][k-2][j])
    return np.array(f)
def obs_of(C2,c2,a2,dirs):
    pair=lambda a,b: float(np.linalg.norm(C2[a]-C2[b]))
    return dict(tau_c=C2@dirs[0],tau_d=C2@dirs[1],taux=[C2@d for d in dirs[2:]],
                bd=c2-c2[HND].mean(), rown=np.linalg.norm(C2,axis=1),
                refc=float(np.linalg.norm(C2[0]-C2[SUPC].mean(0))), refd=float(np.linalg.norm(C2[11]-C2[SUPD].mean(0))),
                an=float(np.linalg.norm(a2)), tc=float(a2@np.sign(dirs[0])/128), td=float(a2@np.sign(dirs[1])/128),
                P=float(np.mean([pair(a,b) for a,b in [(3,4),(3,8),(3,9),(4,8),(4,9),(8,9)]])),
                Pc=float(np.mean([pair(0,j) for j in SUPC])), Pd=float(np.mean([pair(11,j) for j in SUPD])),
                Sc=float(np.mean([pair(a,b) for a,b in [(5,7),(5,10),(7,10)]])),
                Sd=float(np.mean([pair(a,b) for a,b in [(1,2),(1,6),(2,6)]])))
def basis5(C2):
    dc=C2[0]-C2[SUPC].mean(0); e1=dc/np.linalg.norm(dc)
    dd=C2[11]-C2[SUPD].mean(0); dd=dd-(dd@e1)*e1; e2=dd/np.linalg.norm(dd)
    def orth(v,base):
        for b in base: v=v-(v@b)*b
        n=np.linalg.norm(v)
        return v/n if n>1e-9 else None
    vh=orth(C2[HND].mean(0)-C2.mean(0),[e1,e2])
    base=[e1,e2]+([vh] if vh is not None else [])
    mc=orth(C2[CATG].mean(0)-C2.mean(0),base)
    base=base+([mc] if mc is not None else [])
    md=orth(C2[BUL].mean(0)-C2.mean(0),base)
    out=[e1,e2]
    for v in [vh,mc,md]:
        if v is not None: out.append(v)
    return out
Crw=Rl['fc2_w']; crr=Rl['fc2_b']; ar=Rl['fc1_b']
dirs=basis5(Crw); nd=len(dirs)
obs=obs_of(Crw,crr,ar,dirs)
Xr=np.stack([featsA(obs,j,nd) for j in range(12)])
c_all=((Xr-mu_all)/sd_all)@W_all
c_rl=((Xr-mu_rl)/sd_rl)@W_rl
c_bw=((Xr-mu)/sdv)@W_bw
c_avg=(c_all+c_rl+c_bw)/3
print('\nREAL predicted coefficients (3 fits + average):')
print('c_all:'); print(c_all.round(3))
print('c_rl :'); print(c_rl.round(3))
print('c_bw :'); print(c_bw.round(3))
print('c_avg:'); print(c_avg.round(3))
print('fit disagreement (max abs diff all vs rl): %.3f'%np.abs(c_all-c_rl).max())
pickle.dump(dict(c_all=c_all,c_rl=c_rl,c_bw=c_bw,c_avg=c_avg,dirs=dirs,obs=obs,nd=nd),open('/work/final_coef.pkl','wb'))
print('total %.1f s'%(time.time()-t00))
