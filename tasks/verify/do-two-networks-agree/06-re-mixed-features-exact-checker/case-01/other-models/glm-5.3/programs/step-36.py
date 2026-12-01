# WHY: Build and solve a MILP (allowed bounding/LP-MILP analysis) that maximizes D(x)=y_A(x)-y_B(x) over the full box [-1,1]^16, with exact ReLU big-M encodings derived from interval arithmetic on the weights. The solver's witness gives a candidate counterexample point.
import numpy as np, time
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix

W = globals().get('W') if isinstance(globals().get('W'), dict) else {k:v for k,v in globals().items() if k.startswith(('A_','B_'))}
net = {N: dict(W1=np.asarray(W[N+'_W1']),b1=np.asarray(W[N+'_b1']),
               W2=np.asarray(W[N+'_W2']),b2=np.asarray(W[N+'_b2']),
               W3=np.asarray(W[N+'_W3']),b3=np.asarray(W[N+'_b3']),
               W4=np.asarray(W[N+'_W4']),b4=np.asarray(W[N+'_b4'])) for N in ['A','B']}
BOX=1.0

LBs={};UBs={}
for N in ['A','B']:
    n=net[N]
    s1=np.abs(n['W1']).sum(axis=1)
    lb1=n['b1']-BOX*s1; ub1=n['b1']+BOX*s1
    h1lb=np.where(lb1>=0,lb1,0.0); h1ub=np.where(ub1<=0,0.0,np.maximum(ub1,0.0))
    W2p=np.clip(n['W2'],0,None); W2m=np.clip(n['W2'],None,0)
    lb2=n['b2']+W2p@h1lb+W2m@h1ub; ub2=n['b2']+W2p@h1ub+W2m@h1lb
    h2lb=np.where(lb2>=0,lb2,0.0); h2ub=np.where(ub2<=0,0.0,np.maximum(ub2,0.0))
    W3p=np.clip(n['W3'],0,None); W3m=np.clip(n['W3'],None,0)
    lb3=n['b3']+W3p@h2lb+W3m@h2ub; ub3=n['b3']+W3p@h2ub+W3m@h2lb
    LBs[N]=[lb1,lb2,lb3]; UBs[N]=[ub1,ub2,ub3]
    print(N,'max|lb2|',np.abs(lb2).max(),'max ub2',ub2.max(),'max|lb3|',np.abs(lb3).max(),'max ub3',ub3.max())

nv=0; LB=[];UB=[];INT=[]
def alloc(lo,up,integ=0):
    global nv
    LB.append(float(lo));UB.append(float(up));INT.append(integ);nv+=1
    return nv-1

xidx=[alloc(-BOX,BOX) for _ in range(16)]
VI={}
for N in ['A','B']:
    for l in [1,2,3]:
        lo=LBs[N][l-1]; up=UBs[N][l-1]
        VI[(N,l,'p')]=[alloc(lo[j],up[j]) for j in range(256)]
        VI[(N,l,'h')]=[alloc(lo[j] if lo[j]>=0 else 0.0, max(up[j],0.0)) for j in range(256)]
        zl=[]
        for j in range(256):
            if up[j]<=0: zl.append(alloc(0,0,1))
            elif lo[j]>=0: zl.append(alloc(1,1,1))
            else: zl.append(alloc(0,1,1))
        VI[(N,l,'z')]=zl

rowsI=[];rowsJ=[];rowsV=[];RL=[];RU=[];rc=0
def addrow(items,lo,up):
    global rc
    for (j,v) in items:
        rowsI.append(rc);rowsJ.append(j);rowsV.append(v)
    RL.append(lo);RU.append(up);rc+=1

for N in ['A','B']:
    for j in range(256):
        items=[(VI[(N,1,'p')][j],1.0)]
        for i in range(16):
            w=net[N]['W1'][j,i]
            if w!=0: items.append((xidx[i],-w))
        addrow(items, net[N]['b1'][j], net[N]['b1'][j])
    for l in [2,3]:
        Wm=net[N][f'W{l}']; bm=net[N][f'b{l}']
        for j in range(256):
            items=[(VI[(N,l,'p')][j],1.0)]
            row=Wm[j]; nz=np.nonzero(row)[0]
            for k in nz: items.append((VI[(N,l-1,'h')][k],-row[k]))
            addrow(items, bm[j], bm[j])
for N in ['A','B']:
    for l in [1,2,3]:
        lo=LBs[N][l-1]; up=UBs[N][l-1]
        for j in range(256):
            if up[j]<=0: continue
            h=VI[(N,l,'h')][j]; p=VI[(N,l,'p')][j]; z=VI[(N,l,'z')][j]
            if lo[j]>=0:
                addrow([(h,1.0),(p,-1.0)],0.0,0.0)
            else:
                M=-lo[j]; Uh=max(up[j],0.0)
                addrow([(h,1.0),(p,-1.0)],0.0,np.inf)
                addrow([(h,1.0),(p,-1.0),(z,M)],-np.inf,M)
                addrow([(h,1.0),(z,-Uh)],-np.inf,0.0)

A=coo_matrix((rowsV,(rowsI,rowsJ)),shape=(rc,nv)).tocsr()
print('model:',nv,'vars',np.sum(INT),'binary',rc,'rows')

constD=float(net['A']['b4'][0]-net['B']['b4'][0])
results={}
for sign in [1.0,-1.0]:
    c=np.zeros(nv)
    for k in range(256):
        c[VI[('A',3,'h')][k]] += -sign*net['A']['W4'][0,k]
        c[VI[('B',3,'h')][k]] += sign*net['B']['W4'][0,k]
    t0=time.time()
    res=milp(c, constraints=LinearConstraint(A,np.array(RL),np.array(RU)),
             integrality=np.array(INT), bounds=Bounds(np.array(LB),np.array(UB)),
             options={'time_limit':240,'mip_rel_gap':1e-3})
    Dt=None
    if res.x is not None:
        Dt = constD - sign*res.fun
    print(f"sign={sign}: status={res.status} msg={res.message[:80]} time={time.time()-t0:.0f}s D*={Dt}")
    if res.x is not None:
        x=res.x[xidx]
        print('  witness x:', np.round(x,5))
        np.save(f'/work/milp_x_{int(sign)}.npy', x)
        results[sign]=(Dt,x)
np.save('/work/milp_info.npy', np.array([constD]))
