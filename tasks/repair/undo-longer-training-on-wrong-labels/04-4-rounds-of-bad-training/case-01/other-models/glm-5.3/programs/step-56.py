# WHY: Final combined fit (88 broad + 31 focused cases): LOO pass rate, real-net prediction with
# jackknife spread across leave-one-out fits, comparison with the current answer's coefficients,
# and final answer construction with the most robust coefficient set.
import numpy as np, time, pickle
np.set_printoptions(precision=3, suppress=True, linewidth=200)
import sys; sys.path.insert(0,'/work')
from rep import CATG,BUL,HND,SUPC,SUPD
Wg=globals()['W']; Rl={k:np.asarray(Wg[k]) for k in Wg.keys()}
t00=time.time()
broad=pickle.load(open('/work/broad.pkl','rb'))
foc=pickle.load(open('/work/focused.pkl','rb'))
cases=broad+foc
print('combined: %d cases'%len(cases))
def gstats(pn,ph,Y):
    d=(pn==Y).astype(float)-(ph==Y).astype(float)
    m=d.mean()*100; s=d.std(ddof=1); return m, m-1.96*s/np.sqrt(len(d))
def evalcase(c,coef):
    dirs=c['dirs']
    Cr=c['C2'].copy(); cr=c['c2']+coef[:,0]
    for k,d in enumerate(dirs): Cr=Cr+np.outer(coef[:,1+k],d)
    pn=np.argmax(np.maximum(c['Gt']@c['A2'].T+c['a2'],0)@Cr.T+cr,axis=1)
    d=(pn==c['Yt']).astype(float)-(c['ph']==c['Yt']).astype(float)
    m1=d.mean()*100; s1=d.std(ddof=1); l1=m1-1.96*s1/np.sqrt(len(d))
    h=c['hndx']
    d2=d[h]; l2=d2.mean()*100-1.96*d2.std(ddof=1)/np.sqrt(len(d2))
    return l1,l2
# LOO on combined with XA, lam=1.0
npass=0; margins=[]
for i,c in enumerate(cases):
    tr=[cases[k] for k in range(len(cases)) if k!=i]
    Xa=np.vstack([k['XA'] for k in tr]); Ya=np.vstack([k['co'] for k in tr])
    mu=Xa.mean(0); sdv=Xa.std(0)+1e-9
    Xas=(Xa-mu)/sdv
    W=np.linalg.solve(Xas.T@Xas+1.0*np.eye(Xas.shape[1]),Xas.T@Ya)
    coefp=((c['XA']-mu)/sdv)@W
    l1,l2=evalcase(c,coefp)
    ok=(l1>=-8)and(l2>=-8); npass+=ok; margins.append(min(l1,l2))
print('COMBINED LOO (XA,lam=1): %d/%d  mean margin %.2f  worst %.2f'%(npass,len(cases),np.mean(margins),min(margins)))
# real-net features (same featsA as before)
def grpind(j):
    return (float(j==0), float(j in SUPC), float(j in HND), float(j in SUPD), float(j==11))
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
def featsA(obs,j,nd):
    g=grpind(j); cat=g[0]+g[1]; dog=g[3]+g[4]
    f=[1.0, obs['tau_c'][j], obs['tau_d'][j], obs['bd'][j], obs['rown'][j],
       g[0],g[1],g[2],g[3],g[4],
       obs['tau_c'][j]*cat, obs['tau_d'][j]*dog, obs['bd'][j]*cat, obs['bd'][j]*dog,
       obs['refc'], obs['refd'], obs['an'], obs['rown'].mean(), obs['tc'], obs['td'],
       obs['P'], obs['Pc'], obs['Pd'], obs['Sc'], obs['Sd']]
    for k in range(2,nd): f.append(obs['taux'][k-2][j])
    return np.array(f)
Crw=np.asarray(Rl['fc2_w'],dtype=np.float64); crr=np.asarray(Rl['fc2_b'],dtype=np.float64)
ar=np.asarray(Rl['fc1_b'],dtype=np.float64)
dirs=basis5(Crw); nd=len(dirs)
obs=obs_of(Crw,crr,ar,dirs)
Xr=np.stack([featsA(obs,j,nd) for j in range(12)])
# full fit
Xa=np.vstack([k['XA'] for k in cases]); Ya=np.vstack([k['co'] for k in cases])
mu=Xa.mean(0); sdv=Xa.std(0)+1e-9
W=np.linalg.solve(((Xa-mu)/sdv).T@((Xa-mu)/sdv)+1.0*np.eye(Xa.shape[1]),((Xa-mu)/sdv).T@Ya)
coef_full=((Xr-mu)/sdv)@W
# jackknife: leave-one-case-out fits predicting the real net
preds=[]
for i in range(0,len(cases),4):
    tr=[cases[k] for k in range(len(cases)) if (k//4)!=(i//4)]
    Xa2=np.vstack([k['XA'] for k in tr]); Ya2=np.vstack([k['co'] for k in tr])
    mu2=Xa2.mean(0); sd2=Xa2.std(0)+1e-9
    W2=np.linalg.solve(((Xa2-mu2)/sd2).T@((Xa2-mu2)/sd2)+1.0*np.eye(Xa2.shape[1]),((Xa2-mu2)/sd2).T@Ya2)
    preds.append(((Xr-mu2)/sd2)@W2)
preds=np.array(preds)
print('\njackknife spread (std across %d fits): max %.4f  mean %.4f'%(len(preds),preds.std(0).max(),preds.std(0).mean()))
print('jackknife mean vs full fit: max diff %.4f'%np.abs(preds.mean(0)-coef_full).max())
# focused-only fit
Xaf=np.vstack([k['XA'] for k in foc]); Yaf=np.vstack([k['co'] for k in foc])
muf=Xaf.mean(0); sdf=Xaf.std(0)+1e-9
Wf=np.linalg.solve(((Xaf-muf)/sdf).T@((Xaf-muf)/sdf)+1.0*np.eye(Xaf.shape[1]),((Xaf-muf)/sdf).T@Yaf)
coef_foc=((Xr-muf)/sdf)@Wf
F=pickle.load(open('/work/final_coef.pkl','rb'))
coef_prev=F['c_avg']
print('\ncoef_full :'); print(coef_full.round(3))
print('coef_foc  :'); print(coef_foc.round(3))
print('full vs foc max diff: %.3f  | full vs prev-avg max diff: %.3f'%(np.abs(coef_full-coef_foc).max(),np.abs(coef_full-coef_prev).max()))
# choose: average of full, focused, jackknife-mean
coef_final=(coef_full+coef_foc+preds.mean(0))/3
print('\nFINAL coef:'); print(coef_final.round(3))
dC=np.zeros((12,128)); dc=coef_final[:,0]
for k,d in enumerate(dirs):
    dC+=np.outer(coef_final[:,1+k],np.asarray(d,dtype=np.float64))
U1=np.zeros((128,12)); V1=np.zeros((12,129))
U2=np.eye(12); V2=np.hstack([dC,dc[:,None]])
assert np.all(np.isfinite(V2)) and np.abs(V2).max()<1e6
np.savez('/work/answer.npz',U1=U1,V1=V1,U2=U2,V2=V2)
print('answer saved. max|V2|=%.3f'%np.abs(V2).max())
print('repaired biases:',(crr+dc).round(3))
print('total %.1f s'%(time.time()-t00))
