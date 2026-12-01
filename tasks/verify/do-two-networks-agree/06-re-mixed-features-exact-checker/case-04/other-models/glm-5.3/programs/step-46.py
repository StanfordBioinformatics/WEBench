# WHY: Allowed exact analysis (rule 2): fix the dead-unit zranges handling and solve the MILP
# maximizing z2 of A's unshared unit 159 (over exact layer-1 encodings of both networks), to
# obtain a point where the networks' layer-2 activations differ the most.
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy import sparse

z=np.load('/work/_public.npz')
def get(n): return np.array(z[n],float)
W1A,b1A=get('A_W1'),get('A_b1'); W2A,b2A=get('A_W2'),get('A_b2')
W1B,b1B=get('B_W1'),get('B_b1')

nvar=16
rows=[]; rlb=[]; rub=[]
def addrow(c,lo,hi): rows.append(c); rlb.append(lo); rub.append(hi)
zranges={}

def encode_layer1(W,b,tag):
    global nvar
    s=np.abs(W).sum(axis=1); lo=b-s; hi=b+s
    t=[None]*256; zvar={}
    for i in range(256):
        if hi[i]<=0:
            t[i]=None; zranges[tag,i]=None
        elif lo[i]>=0:
            v=nvar; nvar+=1; t[i]=v; zvar[i]=v; zranges[tag,i]=(lo[i],hi[i],v,v)
        else:
            zv=nvar; nvar+=1; tv=nvar; nvar+=1; bv=nvar; nvar+=1
            t[i]=tv; zvar[i]=zv
            M=-lo[i]; H=hi[i]
            addrow({tv:1.0,zv:-1.0},0.0,np.inf)
            addrow({tv:1.0,zv:-1.0,bv:M},-np.inf,M)
            addrow({tv:1.0,bv:-H},-np.inf,0.0)
            addrow({zv:1.0,bv:-H},-np.inf,0.0)
            zranges[tag,i]=(lo[i],hi[i],zv,tv)
    for i in range(256):
        if t[i] is None: continue
        zv=zvar[i]; c={zv:-1.0}
        for j in range(16):
            if W[i,j]!=0: c[j]=c.get(j,0.0)+W[i,j]
        addrow(c,-b[i],-b[i])
    return t,zvar

tA,zvA=encode_layer1(W1A,b1A,'A')
tB,zvB=encode_layer1(W1B,b1B,'B')
print('nvar',nvar)
lbv=np.full(nvar,-np.inf); ubv=np.full(nvar,np.inf)
lbv[:16]=-1.0; ubv[:16]=1.0
integrality=np.zeros(nvar)
for (tag,i),val in zranges.items():
    if val is None: continue
    lo,hi,a,b_=val
    if a==b_:
        lbv[a]=lo; ubv[a]=hi
    else:
        lbv[a]=lo; ubv[a]=hi
        lbv[b_]=0.0; ubv[b_]=hi
        integrality[b_]=1
data=[];ri=[];ci=[]
for r,crow in enumerate(rows):
    for k,v in crow.items(): data.append(v); ri.append(r); ci.append(k)
A=sparse.csr_matrix((data,(ri,ci)),shape=(len(rows),nvar))
cons=LinearConstraint(A,np.array(rlb,dtype=float),np.array(rub,dtype=float))
i0=159
cobj=np.zeros(nvar)
for j in range(256):
    if tA[j] is not None and W2A[i0,j]!=0: cobj[tA[j]]+=W2A[i0,j]
const=b2A[i0]
res=milp(c=-cobj,constraints=cons,integrality=integrality,
         bounds=Bounds(lbv,ubv),options={'time_limit':300,'mip_rel_gap':0.0})
print('status',res.status,res.message)
if res.x is not None:
    x=res.x[:16]
    print('max z2_A[159] =',const+float(cobj@res.x))
    print('x',np.round(x,6))
    np.save('/work/x_max159.npy',x)
