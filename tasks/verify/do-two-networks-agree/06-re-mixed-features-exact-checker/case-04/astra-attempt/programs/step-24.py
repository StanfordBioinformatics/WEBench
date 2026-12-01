# WHY: Build and bound an activation-region verification model defined solely by weight equations, without evaluating any chosen input.
from pathlib import Path
Path('/work/region_milp.py').write_text(r'''
import numpy as np, pickle, time
from scipy.optimize import linprog, milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix, vstack
D=pickle.load(open('/work/symbolic.pkl','rb'))
P=pickle.load(open('/work/pairings.pkl','rb'))
H1,H2,H3=D['history']
E1=np.array(H1['definitions'],float)
E2=np.array(H2['definitions'],float)
E3=np.array(H3['definitions'],float)
n1=len(E1)
caps=np.array([k for k,e in enumerate(E2) if not np.any(e[1:17]) and np.all(e[17:]<=0)],int)
standard=np.array([k for k in range(len(E2)) if k not in set(caps)],int)
print('caps',len(caps),'standard layer2 groups',len(standard),flush=True)
# Reduced variables: inputs, canonical first-layer ReLUs /16, standard layer2 ReLUs /256.
dim1=16+n1
dim=dim1+len(standard)
S=np.concatenate([np.ones(16),np.full(n1,16.)])
Z1=E1[:,1:]/16.
b1=E1[:,0]/16.
Z2=E2[:,1:]*S[None,:]/256.
b2=E2[:,0]/256.
l1=b1-np.sum(np.abs(Z1),axis=1)
u1=b1+np.sum(np.abs(Z1),axis=1)

def first_model(l1,u1):
    rows=[]; rhs=[]
    # All threshold preactivations >=0 defines the searched region.
    for k in caps:
        rows.append(-Z2[k]);rhs.append(b2[k])
    bounds=[(-1.,1.)]*16+[(max(0.,l),max(0.,u)) for l,u in zip(l1,u1)]
    for k in range(n1):
        row=np.zeros(dim1); row[:16]=Z1[k]; row[16+k]=-1.
        rows.append(row);rhs.append(-b1[k])
        if l1[k]>=0:
            rows.append(-row);rhs.append(b1[k])
        elif u1[k]>0:
            slope=u1[k]/(u1[k]-l1[k])
            row=np.zeros(dim1);row[:16]=-slope*Z1[k];row[16+k]=1.
            rows.append(row);rhs.append(slope*(b1[k]-l1[k]))
    return csr_matrix(np.array(rows)),np.array(rhs),bounds

def range_lp(a,b,A,rhs,bounds):
    lo=linprog(a,A_ub=A,b_ub=rhs,bounds=bounds,method='highs')
    hi=linprog(-a,A_ub=A,b_ub=rhs,bounds=bounds,method='highs')
    assert lo.success and hi.success,(lo.message,hi.message)
    # Outward numerical padding is only for MILP conditioning, not an exact certificate.
    margin=1e-6*(1+abs(b)+max(abs(lo.fun),abs(hi.fun)))
    return b+lo.fun-margin,b-hi.fun+margin

start=time.time()
for iteration in range(2):
    A,rhs,bounds=first_model(l1,u1)
    feasible=linprog(np.zeros(dim1),A_ub=A,b_ub=rhs,bounds=bounds,method='highs')
    assert feasible.success,feasible.message
    newlo=[];newhi=[]
    for k in range(n1):
        a=np.zeros(dim1);a[:16]=Z1[k]
        lo,hi=range_lp(a,b1[k],A,rhs,bounds)
        newlo.append(lo);newhi.append(hi)
    l1=np.maximum(l1,newlo);u1=np.minimum(u1,newhi)
    print('first layer bounding round',iteration,'stable active/dead',sum(l1>=0),sum(u1<=0),
          'seconds',time.time()-start,flush=True)
A1,rhs1,bounds1=first_model(l1,u1)
l2=[];u2=[]
for k in standard:
    lo,hi=range_lp(Z2[k],b2[k],A1,rhs1,bounds1)
    l2.append(lo);u2.append(hi)
l2=np.array(l2);u2=np.array(u2)
print('standard layer2 stable active/dead',sum(l2>=0),sum(u2<=0),flush=True)
rows=[np.pad(row,(0,len(standard))) for row in A1.toarray()]
rhs=list(rhs1)
bounds=bounds1+[(max(0.,l),max(0.,u)) for l,u in zip(l2,u2)]
for j,k in enumerate(standard):
    row=np.zeros(dim);row[:dim1]=Z2[k];row[dim1+j]=-1.
    rows.append(row);rhs.append(-b2[k])
    if l2[j]>=0:
        rows.append(-row);rhs.append(b2[k])
    elif u2[j]>0:
        slope=u2[j]/(u2[j]-l2[j])
        row=np.zeros(dim);row[:dim1]=-slope*Z2[k];row[dim1+j]=1.
        rows.append(row);rhs.append(slope*(b2[k]-l2[j]))
A=csr_matrix(np.array(rows));rhs=np.array(rhs)
# Exact symbolic substitution of all active caps into third-layer expressions.
T=np.zeros((1+dim1+len(E2),1+dim),dtype=object)
for j in range(1+dim1):T[j,j]=1
for k in caps:T[1+dim1+k,:1+dim1]=H2['definitions'][k]
for j,k in enumerate(standard):T[1+dim1+k,1+dim1+j]=1
reduced3=np.array(np.array(H3['definitions'],dtype=object)@T,dtype=float)
Sfull=np.concatenate([S,np.full(len(standard),256.)])
Z3=reduced3[:,1:]*Sfull[None,:]/65536.
b3=reduced3[:,0]/65536.
# Output difference in reduced coordinates before layer3 difference terms.
diff0=np.array(D['diff'][:H3['old_dim']],dtype=object)@T
diff0=np.array(diff0,float)/(2.**D['out_exp'])
objbase=diff0[1:]*Sfull
constdiff=diff0[0]
pairs=P[3]
paircoefs=np.array([float(D['diff'][H3['old_dim']+a])/(2.**D['out_exp'])*65536. for a,b in pairs])
assert all(D['diff'][H3['old_dim']+a]==-D['diff'][H3['old_dim']+b] for a,b in pairs)
bounds3=[];boundsdelta=[]
for j,(a,b) in enumerate(pairs):
    la,ua=range_lp(Z3[a],b3[a],A,rhs,bounds)
    ld,ud=range_lp(Z3[a]-Z3[b],b3[a]-b3[b],A,rhs,bounds)
    lb,ub=la-ud,ua-ld
    bounds3.append((la,ua,lb,ub))
    boundsdelta.append((ld,ud))
    if j%40==0:print('third-layer bounds',j,'seconds',time.time()-start,flush=True)
data={k:globals()[k] for k in ['dim','dim1','n1','caps','standard','Z1','b1','l1','u1',
      'Z2','b2','l2','u2','Z3','b3','A','rhs','bounds','pairs','paircoefs','bounds3',
      'boundsdelta','objbase','constdiff']}
with open('/work/region_model.pkl','wb') as f:pickle.dump(data,f)
print('saved region model; seconds',time.time()-start,flush=True)
''')
exec(compile(Path('/work/region_milp.py').read_text(),'/work/region_milp.py','exec'))
