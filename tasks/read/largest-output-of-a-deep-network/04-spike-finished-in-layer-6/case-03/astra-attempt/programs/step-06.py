# WHY: Flatten nested ReLUs using ReLU(a*ReLU(t)-p)=ReLU(a*t-p)
# for a>=0,p>=0, then solve global LPs for their preactivation maxima.
import numpy as np, pickle
from scipy.optimize import linprog
d=pickle.load(open('/work/lpmodel.pkl','rb'))
m=pickle.load(open('/work/symbolic2.pkl','rb'))
z=pickle.load(open('/work/decomp.pkl','rb'))
zero=z['zero']; affine=z['affine']; dec=z['decomp']
caps={}
for j in d['ids'][12:]:
    if j in zero or j in affine: continue
    rest,ab,parents=dec[j]
    assert np.all(rest[1:]==0)
    assert all(c<0 for _,c in ab)
    if not parents:
        cap=rest[0]; penalties={}
    else:
        assert len(parents)==1 and rest[0]==0
        parent,scale=parents[0]
        assert scale>=0
        pc,pp=caps[parent]
        cap=scale*pc
        penalties={v:scale*w for v,w in pp.items()}
    for v,c in ab: penalties[v]=penalties.get(v,0)-c
    caps[j]=(cap,penalties)

fids=sorted({v for _,p in caps.values() for v in p})
F=np.stack([affine[v][:13] for v in fids])
N=12+len(fids)
A=np.zeros((2*len(fids),N)); b=np.zeros(2*len(fids))
for q,f in enumerate(F):
    A[2*q,:12]=f[1:]; A[2*q,12+q]=-1; b[2*q]=-f[0]
    A[2*q+1,:12]=-f[1:]; A[2*q+1,12+q]=-1; b[2*q+1]=f[0]
bounds=[(-1,1)]*12+[(0,None)]*len(fids)
peak_bounds={}
for j,(cap,p) in caps.items():
    c=np.zeros(N)
    for v,w in p.items(): c[12+fids.index(v)]=w
    res=linprog(c,A_ub=A,b_ub=b,bounds=bounds,method='highs',
                options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    assert res.success
    upper=cap-res.fun
    peak_bounds[j]=upper
    outw=d['c'][d['ids'].index(j)]
    print(f"r{j-12}: cap={cap:g}, #penalties={len(p)}, maximum preactivation={upper:.12g}, output weight={outw:g}")
print("Final relevant peaks:", [(j-12,d['c'][d['ids'].index(j)]) for j in caps
                               if peak_bounds[j]>1e-9 and d['c'][d['ids'].index(j)]!=0])
pickle.dump(dict(caps=caps,fids=fids,F=F,A=A,b=b,bounds=bounds,peak_bounds=peak_bounds),
            open('/work/caps.pkl','wb'))
