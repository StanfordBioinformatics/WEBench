# WHY: full proportionality analysis of layer-1 units between A and B (any sign), exact rational
from fractions import Fraction as F
import numpy as np
def toF(a): return F(float(a))
rows = {}
for N in ["A","B"]:
    lst=[]
    for i in range(256):
        v=[toF(W[N+"_W1"][i,j]) for j in range(16)]+[toF(W[N+"_b1"][i])]
        lst.append(v)
    rows[N]=lst
# bounds info
info={}
for N in ["A","B"]:
    s=np.abs(W[N+"_W1"]).sum(axis=1); b=W[N+"_b1"]
    hi=b+s; lo=b-s
    info[N]=(hi<=0, lo>=0)  # dead, alwayson
partners_A={}
for i in range(256):
    v=rows["A"][i]
    nz=[t for t in v if t!=0]
    if not nz: partners_A[i]=[]; continue
    ps=[]
    for j in range(256):
        w=rows["B"][j]
        nzb=[t for t in w if t!=0]
        if len(nzb)==0: continue
        # find ratio from first nonzero of v that is nonzero in w
        r=None
        for t_idx,t in enumerate(v):
            if t!=0 and w[t_idx]!=0:
                r=w[t_idx]/t; break
        if r is None: continue
        if all((w[t_idx]==0) == (t==0) for t_idx,t in enumerate(v)) and all(w[t_idx]==r*t for t_idx,t in enumerate(v)):
            ps.append((j,r))
    partners_A[i]=ps
deadA, onA = info["A"]; deadB, onB = info["B"]
n_pos=n_neg=0
unpaired=[]
for i in range(256):
    ps=partners_A[i]
    if not ps: unpaired.append(i)
    for j,r in ps:
        if r>0: n_pos+=1
        else: n_neg+=1
print("A units with no B partner:", unpaired)
print("total proportional pairs:", n_pos+n_neg, "pos:",n_pos,"neg:",n_neg)
# categorize
cat = {}
for i in range(256):
    k = ("dead" if deadA[i] else ("on" if onA[i] else "mix"), len(partners_A[i]),
         tuple(sorted(set(("dead" if deadB[j] else ("on" if onB[j] else "mix")) for j,r in partners_A[i]))))
    cat[k]=cat.get(k,0)+1
for k in sorted(cat, key=str): print(k, cat[k])
# also B units with no A partner
partB=set(j for i in range(256) for j,r in partners_A[i])
print("B units with no A partner:", [j for j in range(256) if j not in partB])
