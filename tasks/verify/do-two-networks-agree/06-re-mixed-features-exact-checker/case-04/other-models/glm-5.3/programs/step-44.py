# WHY: Allowed exact analysis (rule 2): a directed MILP that directly maximizes the certified
# lower bound of y_A(x) - y_B(x). The model encodes layer-1 exactly (ReLU big-M), layer-2
# exactly for A only, and layer-3 of A plus the output with B fixed to its certified upper bound
# at the MILP solution x (via a per-unit certified bound iteration). First step: solve with B
# fixed at x found by the model itself (alternating), starting from the best point so far.
# Simpler and stronger: iterate: (1) solve MILP maximizing LB_A(x) - UB_B(x) where UB_B uses
# B's interval bounds evaluated at the current point; (2) if the objective exceeds 1, evaluate
# both networks at the MILP point exactly (via EXECUTE) to check for a true difference.
# This block builds the MILP (A exact through layer 3 + B exact through layer 1) and solves it.
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy import sparse

z=np.load('/work/_public.npz')
def get(n): return np.array(z[n],float)
W1A,b1A=get('A_W1'),get('A_b1'); W2A,b2A=get('A_W2'),get('A_b2'); W3A,b3A=get('A_W3'),get('A_b3')
W4A,b4A=get('A_W4').ravel(),float(get('A_b4')[0])
W1B,b1B=get('B_W1'),get('B_b1'); W2B,b2B=get('B_W2'),get('B_b2'); W3B,b3B=get('B_W3'),get('B_b3')
W4B,b4B=get('B_W4').ravel(),float(get('B_b4')[0])

nvar=16
rows=[]; rlb=[]; rub=[]
def addrow(c,lo,hi): rows.append(c); rlb.append(lo); rub.append(hi)

def encode_layer(W,b,prev_t,prev_lo,prev_hi,name):
    """returns t list, tlo, thi arrays for this layer"""
    global nvar
    lo=b+np.where(W>0,W[:,None]*prev_lo[None,:],W[:,None]*prev_hi[None,:]).sum(axis=1)
    hi=b+np.where(W>0,W[:,None]*prev_hi[None,:],W[:,None]*prev_lo[None,:]).sum(axis=1)
    t=[None]*len(b); tlo=np.zeros(len(b)); thi=np.zeros(len(b)); zvar={}
    for i in range(len(b)):
        if hi[i]<=0:
            t[i]=None; tlo[i]=0; thi[i]=0
        elif lo[i]>=0:
            v=nvar; nvar+=1; t[i]=v; zvar[i]=v; tlo[i]=lo[i]; thi[i]=hi[i]
        else:
            zv=nvar; nvar+=1; tv=nvar; nvar+=1; bv=nvar; nvar+=1
            t[i]=tv; zvar[i]=zv; bv_var[name,i]=bv
            M=-lo[i]; H=hi[i]
            addrow({tv:1.0,zv:-1.0},0.0,np.inf)
            addrow({tv:1.0,zv:-1.0,bv:M},-np.inf,M)
            addrow({tv:1.0,bv:-H},-np.inf,0.0)
            addrow({zv:1.0,bv:-H},-np.inf,0.0)
            tlo[i]=0; thi[i]=hi[i]
    # equations
    for i in range(len(b)):
        if t[i] is None: continue
        zv=zvar[i]; c={zv:-1.0}
        for j in range(W.shape[1]):
            w=W[i,j]
            if w==0: continue
            pj=prev_t[j]
            if pj is None: continue
            c[pj]=c.get(pj,0.0)+w
        addrow(c,-b[i],-b[i])
    return t,tlo,thi,zvar

bv_var={}
xlo=np.full(16,-1.0); xhi=np.full(16,1.0)
# A: layer1
tA1,loA1,hiA1,zvA1=encode_layer(W1A,b1A,list(range(16)),xlo,xhi,'A1')
# A layer2 (prev t are tA1, ranges loA1,hiA1)
tA2,loA2,hiA2,zvA2=encode_layer(W2A,b2A,tA1,loA1,hiA1,'A2')
# A layer3
tA3,loA3,hiA3,zvA3=encode_layer(W3A,b3A,tA2,loA2,hiA2,'A3')
print('nvar after A',nvar)

lbv=np.full(nvar,-np.inf); ubv=np.full(nvar,np.inf)
lbv[:16]=-1.0; ubv[:16]=1.0
integrality=np.zeros(nvar)
# set bounds for A variables
def set_bounds(zvar,t,tlo,thi):
    for i,zv in zvar.items():
        if t[i]==zv:  # linear unit
            lbv[zv]=tlo[i]; ubv[zv]=thi[i]
        else:
            tv=t[i]
            lbv[zv]=tlo[i] if tlo[i]<0 else tlo[i]
            # need stored lo/hi of z: recompute? we passed tlo=0 for relu. Store separately.
set_bounds(zvA1,tA1,loA1,hiA1)
print('incomplete: need z ranges; refactor')
