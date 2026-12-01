# WHY: Construct a reduced ReLU optimization model and tighten global preactivation bounds by LP.
import numpy as np, pickle
from fractions import Fraction as F
from scipy.optimize import linprog
S=pickle.load(open("/work/reduced.pkl","rb"))
ids=S["active"]; pos={i:12+j for j,i in enumerate(ids)}
n=12+len(ids)
scale={i:S["layers"][S["origins"][i][0]][S["origins"][i][1]][i] for i in ids}
P=[];B=[];Q=[];QB=[]
for i in ids:
    e=S["nodes"][i];sf=scale[i]
    q={j:sf*c/(scale[j] if j>12 else 1) for j,c in e.items() if j}
    row=np.zeros(n)
    for j,c in q.items():row[pos[j] if j>12 else j-1]=float(c)
    P.append(row);B.append(float(sf*e.get(0,F(0))))
    Q.append(q);QB.append(sf*e.get(0,F(0)))
P=np.array(P);B=np.array(B)
obj=np.zeros(n)
for i,c in S["out"].items():
    if i:obj[pos[i] if i>12 else i-1]=float(c/(scale[i] if i>12 else 1))
constant=float(S["out"].get(0,0))
vb=[(-1.,1.)]*12+[(0.,None)]*len(ids)
rows=[];rhs=[];lo=[];hi=[]
for t,i in enumerate(ids):
    a=P[t];b=B[t]
    if not np.any(a[12:]):
        l=b-np.sum(np.abs(a[:12]));u=b+np.sum(np.abs(a[:12]))
    else:
        A=np.array(rows) if rows else None
        z=np.array(rhs) if rows else None
        rlo=linprog(a,A_ub=A,b_ub=z,bounds=vb,method="highs")
        rhi=linprog(-a,A_ub=A,b_ub=z,bounds=vb,method="highs")
        assert rlo.success and rhi.success,(i,rlo.message,rhi.message)
        l=rlo.fun+b;u=-rhi.fun+b
        eps=1e-8*(1+max(abs(l),abs(u)))
        l-=eps;u+=eps
    lo.append(l);hi.append(u)
    h=pos[i]
    vb[h]=(max(0.,l),max(0.,u))
    rr=a.copy();rr[h]-=1
    rows.append(rr);rhs.append(-b)
    if u<=0:
        pass
    elif l>=0:
        rr=-a.copy();rr[h]+=1
        rows.append(rr);rhs.append(b)
    else:
        slope=u/(u-l)
        rr=-slope*a;rr[h]+=1
        rows.append(rr);rhs.append(slope*(b-l))
    print("node",i,"origin",S["origins"][i],"scale",scale[i],
          "pre bounds",round(l,7),round(u,7),"output coefficient",obj[h])
R=linprog(-obj,A_ub=np.array(rows),b_ub=np.array(rhs),bounds=vb,method="highs")
print("LP upper bound on output:",constant-R.fun,R.message)
np.savez("/work/model.npz",P=P,B=B,obj=obj,constant=np.array(constant),
         lo=np.array(lo),hi=np.array(hi),ids=np.array(ids),
         Aub=np.array(rows),bub=np.array(rhs),vl=np.array([v[0] for v in vb]),
         vu=np.array([np.inf if v[1] is None else v[1] for v in vb]))
pickle.dump(dict(Q=Q,QB=QB,scale=scale),open("/work/model_exact.pkl","wb"))
