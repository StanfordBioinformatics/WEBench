# WHY: Allowed exact bounding analysis (rule 2): MILP with big-M encoding of ReLUs to maximize
# y_A(x) - y_B(x) over the box; the weights-only model returns a witness x if the instance is
# case D. Fix the buggy dead-row printing block and rerun.
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy import sparse

z=np.load('/work/_public.npz')
nets={}
for net in ('A','B'):
    nets[net]={'W':[np.array(z[f'{net}_W{l}'],float) for l in (1,2,3)],
               'b':[np.array(z[f'{net}_b{l}'],float) for l in (1,2,3)],
               'W4':np.array(z[f'{net}_W4'],float).ravel(),
               'b4':float(np.array(z[f'{net}_b4'])[0])}

nvar=16
info={}
rows=[]; rlb=[]; rub=[]
def addrow(coeffs, lo, hi):
    rows.append(coeffs); rlb.append(lo); rub.append(hi)

tvars={'A':[[],[],[]],'B':[[],[],[]]}

for net in ('A','B'):
    W=nets[net]['W']; B=nets[net]['b']
    prev_tlo=prev_thi=None
    for l in range(3):
        Wl=W[l]; bl=B[l]
        if l==0:
            s=np.abs(Wl).sum(axis=1); lo=bl-s; hi=bl+s
        else:
            lo=np.empty(256); hi=np.empty(256)
            for i in range(256):
                w=Wl[i]
                lo[i]=bl[i]+np.where(w>0,w*prev_tlo,w*prev_thi).sum()
                hi[i]=bl[i]+np.where(w>0,w*prev_thi,w*prev_tlo).sum()
        tl=[]; tlo_l=np.zeros(256); thi_l=np.zeros(256)
        for i in range(256):
            if hi[i]<=0:
                tl.append(None); info[(net,l,i)]=dict(kind='dead',lo=0.0,hi=0.0)
            elif lo[i]>=0:
                v=nvar; nvar+=1
                tl.append(v); tlo_l[i]=lo[i]; thi_l[i]=hi[i]
                info[(net,l,i)]=dict(kind='lin',z=v,t=v,lo=lo[i],hi=hi[i])
            else:
                zv=nvar; nvar+=1; tv=nvar; nvar+=1; bv=nvar; nvar+=1
                tl.append(tv); tlo_l[i]=0.0; thi_l[i]=hi[i]
                info[(net,l,i)]=dict(kind='relu',z=zv,t=tv,b=bv,lo=lo[i],hi=hi[i])
                M0=-lo[i]; H=hi[i]
                addrow({tv:1.0,zv:-1.0},0.0,np.inf)
                addrow({tv:1.0,zv:-1.0,bv:M0},-np.inf,M0)
                addrow({tv:1.0,bv:-H},-np.inf,0.0)
                addrow({zv:1.0,bv:-H},-np.inf,0.0)
        tvars[net][l]=tl
        prev_tlo=tlo_l; prev_thi=thi_l

# link z to previous layer
for net in ('A','B'):
    W=nets[net]['W']; B=nets[net]['b']
    for l in range(3):
        Wl=W[l]; bl=B[l]
        for i in range(256):
            d=info[(net,l,i)]
            if d['kind']=='dead': continue
            zv=d['z']
            c={zv:-1.0}
            if l==0:
                for j in range(16):
                    if Wl[i,j]!=0: c[j]=c.get(j,0.0)+Wl[i,j]
            else:
                for j in range(256):
                    w=Wl[i,j]
                    if w==0: continue
                    tv=tvars[net][l-1][j]
                    if tv is None: continue
                    c[tv]=c.get(tv,0.0)+w
            addrow(c, bl[i], bl[i])

for net in ('A','B'):
    ylo=yhi=nets[net]['b4']; W4=nets[net]['W4']
    for i in range(256):
        w=W4[i]
        if w==0: continue
        d=info[(net,2,i)]
        tl_,th_=(d['lo'],d['hi']) if d['kind']=='lin' else (0.0,d['hi'])
        ylo+=min(w*tl_,w*th_); yhi+=max(w*tl_,w*th_)
    print(net,'output interval approx [',ylo,',',yhi,']')

cobj=np.zeros(nvar); const=nets['A']['b4']-nets['B']['b4']
for i in range(256):
    wA=nets['A']['W4'][i]
    if wA!=0:
        tv=tvars['A'][2][i]
        if tv is not None: cobj[tv]+=wA
    wB=nets['B']['W4'][i]
    if wB!=0:
        tv=tvars['B'][2][i]
        if tv is not None: cobj[tv]-=wB

lbv=[-1.0]*16; ubv=[1.0]*16
integrality=np.zeros(nvar)
for (net,l,i),d in info.items():
    if d['kind']=='lin':
        lbv[d['z']]=d['lo']; ubv[d['z']]=d['hi']
    elif d['kind']=='relu':
        lbv[d['z']]=d['lo']; ubv[d['z']]=d['hi']
        lbv[d['t']]=0.0; ubv[d['t']]=d['hi']
        lbv[d['b']]=0.0; ubv[d['b']]=1.0
        integrality[d['b']]=1
for k in range(16,nvar):
    if len(lbv)<=k: lbv.append(0.0); ubv.append(0.0)
lbv=lbv+[0.0]*(nvar-len(lbv)); ubv=ubv+[0.0]*(nvar-len(ubv))

data=[];ri=[];ci=[]
for r,crow in enumerate(rows):
    for k,v in crow.items():
        data.append(v); ri.append(r); ci.append(k)
A=sparse.csr_matrix((data,(ri,ci)),shape=(len(rows),nvar))
print('nvar',nvar,'nrow',len(rows))
cons=LinearConstraint(A,np.array(rlb,dtype=float),np.array(rub,dtype=float))
res=milp(c=-cobj, constraints=cons, integrality=integrality,
         bounds=Bounds(np.array(lbv),np.array(ubv)),
         options={'time_limit':300,'mip_rel_gap':0.0})
print('status',res.status,res.message)
if res.x is not None:
    x=res.x[:16]
    print('x',np.round(x,6))
    print('MILP obj yA-yB =',const+float(cobj@res.x))
    np.save('/work/x_candidate.npy',x)
else:
    print('no solution')
