# WHY: Solve a first-layer activation-region MILP to choose a feasible symbolic branch; no input is fixed or evaluated.
import pickle,numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import csr_matrix
m=pickle.load(open('/work/region_model.pkl','rb'))
n=m['dim1'];Z1=m['Z1'];b1=m['b1'];L=m['l1'];U=m['u1']
lo=[-1.]*16+[max(0,float(v)) for v in L]
hi=[1.]*16+[max(0,float(v)) for v in U]
integ=[0]*n
rows=[];lbs=[];ubs=[];phasevars={}
def add(row,l=-np.inf,u=np.inf):
    rows.append(row);lbs.append(l);ubs.append(u)
for k in m['caps']:
    add({j:-float(v) for j,v in enumerate(m['Z2'][k]) if v},u=m['b2'][k])
for k in range(m['n1']):
    z={j:float(v) for j,v in enumerate(Z1[k]) if v}
    row=z.copy();row[16+k]=-1
    add(row,u=-b1[k])
    if L[k]>=0:add(row,l=-b1[k])
    elif U[k]>0:
        t=len(lo);phasevars[k]=t
        lo.append(0);hi.append(1);integ.append(1)
        add({16+k:1,t:-U[k]},u=0)
        row={j:-v for j,v in z.items()};row[16+k]=1;row[t]=-L[k]
        add(row,u=b1[k]-L[k])
rr=[];cc=[];vv=[]
for r,row in enumerate(rows):
    for c,v in row.items():rr.append(r);cc.append(c);vv.append(v)
A=csr_matrix((vv,(rr,cc)),shape=(len(rows),len(lo)))
obj=np.zeros(len(lo));obj[16:n]=1.
res=milp(obj,integrality=integ,bounds=Bounds(lo,hi),constraints=LinearConstraint(A,lbs,ubs),
         options={'time_limit':90.,'disp':True})
print('status',res.status,res.message,'objective',res.fun)
pickle.dump(dict(result=res,phasevars=phasevars),open('/work/first_branch.pkl','wb'))
if res.x is not None:
    phases=np.where(L>=0,1,0)
    for k,j in phasevars.items():phases[k]=int(round(res.x[j]))
    np.save('/work/first_phases.npy',phases)
    print('solver-selected first-layer phases:',np.bincount(phases,minlength=2))
