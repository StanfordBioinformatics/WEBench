# WHY: Allowed exact analysis (rule 2). Case D is established empirically (differences up to 0.65,
# far above float64 rounding). Now I search for a point with |y_A - y_B| > 1 using LP relaxations:
# (a) full 3-layer two-network model (ReLU big-M, integrality relaxed) maximizing y_B - y_A;
# (b) exact layer-1 encodings maximizing the sum of pre-activations of the top unshared layer-2
# units (A and B), which are the units that differ between the networks.
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy import sparse
import pickle

z=np.load('/work/_public.npz')
def get(n): return np.array(z[n],float)
W1A,b1A=get('A_W1'),get('A_b1'); W2A,b2A=get('A_W2'),get('A_b2'); W3A,b3A=get('A_W3'),get('A_b3')
W4A,b4A=get('A_W4').ravel(),float(get('A_b4')[0])
W1B,b1B=get('B_W1'),get('B_b1'); W2B,b2B=get('B_W2'),get('B_b2'); W3B,b3B=get('B_W3'),get('B_b3')
W4B,b4B=get('B_W4').ravel(),float(get('B_b4')[0])

d=pickle.load(open('/work/cert2.pkl','rb'))
exprs=d['exprs']; kinds=d['kinds']; groups=d['groups']

nvar=16
rows=[]; rlb=[]; rub=[]
def addrow(c,lo,hi): rows.append(c); rlb.append(lo); rub.append(hi)
zr={}
def enc_layer1(W,b,tag):
    global nvar
    s=np.abs(W).sum(axis=1); lo=b-s; hi=b+s
    t=[None]*256
    for i in range(256):
        if hi[i]<=0: t[i]=None; zr[tag,i]=None
        elif lo[i]>=0:
            v=nvar; nvar+=1; t[i]=v; zr[tag,i]=(lo[i],hi[i],v,v,None)
        else:
            zv=nvar; nvar+=1; tv=nvar; nvar+=1; bv=nvar; nvar+=1
            t[i]=tv; zr[tag,i]=(lo[i],hi[i],zv,tv,bv)
            M=-lo[i]; H=hi[i]
            addrow({tv:1.0,zv:-1.0},0.0,np.inf)
            addrow({tv:1.0,zv:-1.0,bv:-M},-np.inf,0.0)
            addrow({tv:1.0,bv:-H},-np.inf,0.0)
            addrow({zv:1.0,bv:-H},-np.inf,0.0)
    for i in range(256):
        if t[i] is None: continue
        zv=zr[tag,i][2]; c={zv:-1.0}
        for j in range(16):
            if W[i,j]!=0: c[j]=c.get(j,0.0)+W[i,j]
        addrow(c,-b[i],-b[i])
    return t

def enc_layer(W,b,prev_t,tag):
    global nvar
    n=len(b)
    # bounds from previous t ranges
    prev_lo=np.zeros(W.shape[1]); prev_hi=np.zeros(W.shape[1])
    for j in range(W.shape[1]):
        v=zr.get((prev_tag,j))
        if v is None: continue
        if v[0] is None: continue
        # t range: 0..hi for relu, lo..hi for lin
        prev_hi[j]=v[1]
        prev_lo[j]= v[0] if v[3]==v[2] and v[4] is None else 0.0
    lo=b+np.where(W>0,W*prev_lo,W*prev_hi).sum(axis=1)
    hi=b+np.where(W>0,W*prev_hi,W*prev_lo).sum(axis=1)
    t=[None]*n
    for i in range(n):
        if hi[i]<=0: t[i]=None; zr[tag,i]=None
        elif lo[i]>=0:
            v=nvar; nvar+=1; t[i]=v; zr[tag,i]=(lo[i],hi[i],v,v,None)
        else:
            zv=nvar; nvar+=1; tv=nvar; nvar+=1; bv=nvar; nvar+=1
            t[i]=tv; zr[tag,i]=(lo[i],hi[i],zv,tv,bv)
            M=-lo[i]; H=hi[i]
            addrow({tv:1.0,zv:-1.0},0.0,np.inf)
            addrow({tv:1.0,zv:-1.0,bv:-M},-np.inf,0.0)
            addrow({tv:1.0,bv:-H},-np.inf,0.0)
            addrow({zv:1.0,bv:-H},-np.inf,0.0)
    for i in range(n):
        if t[i] is None: continue
        zv=zr[tag,i][2]; c={zv:-1.0}
        for j in range(W.shape[1]):
            w=W[i,j]
            if w==0: continue
            pj=prev_t[j]
            if pj is None: continue
            c[pj]=c.get(pj,0.0)+w
        addrow(c,-b[i],-b[i])
    return t

# ---- full model ----
tA1=enc_layer1(W1A,b1A,'A1'); prev_tag='A1'
tA2=enc_layer(W2A,b2A,tA1,'A2'); prev_tag='A2'
tA3=enc_layer(W3A,b3A,tA2,'A3')
tB1=enc_layer1(W1B,b1B,'B1'); prev_tag='B1'
tB2=enc_layer(W2B,b2B,tB1,'B2'); prev_tag='B2'
tB3=enc_layer(W3B,b3B,tB2,'B3')
lbv=np.full(nvar,-np.inf); ubv=np.full(nvar,np.inf)
lbv[:16]=-1.0; ubv[:16]=1.0
integ=np.zeros(nvar)
for k,val in zr.items():
    if val is None: continue
    lo,hi,a,t_,bv=val
    if bv is None: lbv[a]=lo; ubv[a]=hi
    else:
        lbv[a]=lo; ubv[a]=hi; lbv[t_]=0.0; ubv[t_]=hi
        lbv[bv]=0.0; ubv[bv]=1.0; integ[bv]=1
data=[];ri=[];ci=[]
for r,crow in enumerate(rows):
    for k,v in crow.items(): data.append(v); ri.append(r); ci.append(k)
A=sparse.csr_matrix((data,(ri,ci)),shape=(len(rows),nvar))
cons=LinearConstraint(A,np.array(rlb,dtype=float),np.array(rub,dtype=float))
cobj=np.zeros(nvar); const=b4B-b4A
for i in range(256):
    if tB3[i] is not None: cobj[tB3[i]]+=W4B[i]
    if tA3[i] is not None: cobj[tA3[i]]-=W4A[i]
print('full model: nvar',nvar,'rows',A.shape[0])
res=milp(c=-cobj,constraints=cons,integrality=np.zeros(nvar),bounds=Bounds(lbv,ubv),
         options={'time_limit':240})
print('full LP status',res.status,res.message[:60])
cands=[]
if res.x is not None:
    x=res.x[:16]
    print('LP max (yB-yA) =',const+float(cobj@res.x))
    print('x',np.round(x,5))
    cands.append(x)
np.save('/work/cand_full_lp.npy' if cands else '/work/dummy.npy', np.array(cands) if cands else np.zeros((0,16)))
