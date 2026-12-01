# WHY: Rebuild the final answer with the FOCUSED-fit coefficients (validated 28/31 LOO in the
# real-like regime, mean margin -4.1, which is the regime the real net belongs to); verify format.
import numpy as np, pickle
np.set_printoptions(precision=3, suppress=True, linewidth=200)
import sys; sys.path.insert(0,'/work')
from rep import CATG,BUL,HND,SUPC,SUPD
Wg=globals()['W']; Rl={k:np.asarray(Wg[k]) for k in Wg.keys()}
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
foc=pickle.load(open('/work/focused.pkl','rb'))
Crw=np.asarray(Rl['fc2_w'],dtype=np.float64); crr=np.asarray(Rl['fc2_b'],dtype=np.float64)
ar=np.asarray(Rl['fc1_b'],dtype=np.float64)
dirs=basis5(Crw); nd=len(dirs)
obs=obs_of(Crw,crr,ar,dirs)
Xr=np.stack([featsA(obs,j,nd) for j in range(12)])
# focused fit (all 31 focused cases, lam=1.0)
Xa=np.vstack([k['XA'] for k in foc]); Ya=np.vstack([k['co'] for k in foc])
mu=Xa.mean(0); sdv=Xa.std(0)+1e-9
W=np.linalg.solve(((Xa-mu)/sdv).T@((Xa-mu)/sdv)+1.0*np.eye(Xa.shape[1]),((Xa-mu)/sdv).T@Ya)
coef=((Xr-mu)/sdv)@W
print('REAL coef (focused fit):'); print(coef.round(3))
dC=np.zeros((12,128)); dc=coef[:,0]
for k,d in enumerate(dirs):
    dC+=np.outer(coef[:,1+k],np.asarray(d,dtype=np.float64))
U1=np.zeros((128,12)); V1=np.zeros((12,129))
U2=np.eye(12); V2=np.hstack([dC,dc[:,None]])
assert np.all(np.isfinite(V2)) and np.abs(V2).max()<1e6 and np.all(np.isfinite(U1)) and np.all(np.isfinite(V1))
np.savez('/work/answer.npz',U1=U1,V1=V1,U2=U2,V2=V2)
z=np.load('/work/answer.npz')
print('shapes:',z['U1'].shape,z['V1'].shape,z['U2'].shape,z['V2'].shape)
print('max abs: U1=%.3f V1=%.3f U2=%.3f V2=%.3f'%(np.abs(z['U1']).max(),np.abs(z['V1']).max(),np.abs(z['U2']).max(),np.abs(z['V2']).max()))
print('repaired fc2_b:',(crr+dc).round(3))
print('dC row norms:',np.linalg.norm(dC,axis=1).round(3))
print('repaired fc2 row norms:',np.linalg.norm(Crw+dC,axis=1).round(2))
