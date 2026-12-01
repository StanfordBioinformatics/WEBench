# WHY: Solve an activation-region MILP with exact ReLU constraints and a counterexample inequality; no forward network evaluation occurs.
from pathlib import Path
Path('/work/solve_region.py').write_text(r'''
import numpy as np,pickle,time,sys
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import csr_matrix
m=pickle.load(open('/work/region_model.pkl','rb'))
globals().update(m)
sgn=float(sys.argv[1]) if len(sys.argv)>1 else -1.
timelimit=float(sys.argv[2]) if len(sys.argv)>2 else 240.
# All rows are represented as coefficient dictionaries and lower/upper bounds.
rows=[];rl=[];ru=[]
for row,b in zip(A.toarray(),rhs):
    rows.append({i:float(v) for i,v in enumerate(row) if v});rl.append(-np.inf);ru.append(float(b))
lbs=[float(l) for l,u in bounds];ubs=[float(u) for l,u in bounds];integ=[0]*dim
def var(lo,hi,integer=0):
    j=len(lbs);lbs.append(float(lo));ubs.append(float(hi));integ.append(integer);return j
def add(c,lo=-np.inf,hi=np.inf):
    rows.append({i:float(v) for i,v in c.items() if v});rl.append(float(lo));ru.append(float(hi))
def aff(a):
    return {i:float(v) for i,v in enumerate(a) if v}
def exact_relu(a,b,L,U,h):
    if U<=0: return
    if L>=0: return # equality is already in the LP model
    t=var(0,1,1)
    # h <= U*t; h <= z-L*(1-t)
    add({h:1,t:-U},hi=0)
    q={i:-v for i,v in aff(a).items()};q[h]=q.get(h,0)+1;q[t]=-L
    add(q,hi=b-L)
for k in range(n1):
    a=np.zeros(dim);a[:16]=Z1[k]
    exact_relu(a,b1[k],l1[k],u1[k],16+k)
for j,k in enumerate(standard):
    a=np.zeros(dim);a[:dim1]=Z2[k]
    exact_relu(a,b2[k],l2[j],u2[j],dim1+j)
dvars=[]
for j,(ka,kb) in enumerate(pairs):
    za,zb=Z3[ka],Z3[kb];ba,bb=b3[ka],b3[kb]
    la,ua,lb,ub=bounds3[j];ld,ud=boundsdelta[j]
    dv=var(min(0,ld),max(0,ud));dvars.append(dv)
    da=za-zb;db=ba-bb
    if la>=0 or lb>=0:
        # Matching active phases.
        add(aff(za),lo=-ba);add(aff(zb),lo=-bb)
        q={i:-v for i,v in aff(da).items()};q[dv]=1
        add(q,lo=db,hi=db)
    elif ua<=0 or ub<=0:
        add(aff(za),hi=-ba);add(aff(zb),hi=-bb)
        add({dv:1},lo=0,hi=0)
    else:
        t=var(0,1,1)
        # z <= U*t and z >= L*(1-t), for both networks.
        for z,b,L,U in [(za,ba,la,ua),(zb,bb,lb,ub)]:
            q=aff(z);q[t]=-U;add(q,hi=-b)
            q=aff(z);q[t]=L;add(q,lo=L-b)
        # d = t * (zA-zB), using the tight difference bounds.
        add({dv:1,t:-ud},hi=0)
        add({dv:1,t:-ld},lo=0)
        q={i:-v for i,v in aff(da).items()};q[dv]=1;q[t]=-ld
        add(q,hi=db-ld)
        q={i:-v for i,v in aff(da).items()};q[dv]=1;q[t]=-ud
        add(q,lo=db-ud)
obj=np.zeros(len(lbs));obj[:dim]=objbase
for j,dv in enumerate(dvars):obj[dv]=paircoefs[j]
# Search for either a positive or negative signed difference, depending on sgn.
add({i:sgn*v for i,v in enumerate(obj) if v},lo=1.2-sgn*constdiff)
rr=[];cc=[];vv=[]
for r,row in enumerate(rows):
    for c,v in row.items():rr.append(r);cc.append(c);vv.append(v)
mat=csr_matrix((vv,(rr,cc)),shape=(len(rows),len(lbs)))
print('MILP',len(lbs),'variables',sum(integ),'binary',len(rows),'constraints','sign',sgn,flush=True)
start=time.time()
res=milp(-sgn*obj,integrality=np.array(integ),bounds=Bounds(lbs,ubs),
         constraints=LinearConstraint(mat,np.array(rl),np.array(ru)),
         options={'time_limit':timelimit,'mip_rel_gap':0.5,'disp':True})
print('elapsed',time.time()-start,'status',res.status,res.message,flush=True)
print('objective',res.fun,'gap',getattr(res,'mip_gap',None),flush=True)
tag='neg' if sgn<0 else 'pos'
with open('/work/milp_'+tag+'.pkl','wb') as f:pickle.dump(res,f)
if res.x is not None:
    np.save('/work/milp_'+tag+'_point.npy',res.x[:16][None,:])
    print('MILP witness',res.x[:16].tolist(),flush=True)
''')
import subprocess
r=subprocess.run(['python','/work/solve_region.py','-1','240'],text=True,capture_output=True)
print(r.stdout[-16000:])
print(r.stderr[-2000:])
