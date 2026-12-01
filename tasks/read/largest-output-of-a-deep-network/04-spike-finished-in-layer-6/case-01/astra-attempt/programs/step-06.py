# WHY: Compute globally valid LP bounds for the symbolic network, not outputs at selected inputs.
import numpy as np, pickle
from scipy.optimize import linprog
D=pickle.load(open("/work/symbolic2.pkl","rb"))
defs=D["defs"]; ids=list(range(12))+sorted(D["relevant"])
idx={j:i for i,j in enumerate(ids)}; n=len(ids)
rows=[]; rhs=[]; vb=[(-1.,1.)]*12
prebounds={}
def vector(e):
    a=np.zeros(n)
    for j,v in e.items():
        if j!=-1: a[idx[j]]=float(v)
    return a,float(e.get(-1,0))
def solve(c, count):
    return linprog(c[:count],A_ub=np.array(rows)[:,:count] if rows else None,
                   b_ub=np.array(rhs) if rows else None,bounds=vb,method="highs")
for q in ids[12:]:
    i=idx[q]; a,b=vector(defs[q])
    rlo=solve(a,i); rhi=solve(-a,i)
    assert rlo.success and rhi.success, (q,rlo.message,rhi.message)
    lo=rlo.fun+b; hi=-rhi.fun+b
    eps=1e-8*(1+max(abs(lo),abs(hi)))
    L=lo-eps; U=hi+eps
    prebounds[q]=(L,U)
    vb.append((max(0.,L),max(0.,U)))
    if U<=0:
        vb[-1]=(0.,0.)
    elif L>=0:
        r=a.copy();r[i]-=1
        rows += [r,-r];rhs += [-b,b]
    else:
        r=a.copy();r[i]-=1
        rows.append(r);rhs.append(-b)
        alpha=U/(U-L)
        r=-alpha*a;r[i]+=1
        rows.append(r);rhs.append(alpha*(b-L))
    print(q,D["origins"][q][0],f"preactivation [{lo:.9g}, {hi:.9g}]",
          "ZERO" if U<=0 else "LINEAR" if L>=0 else "")
out,b=vector(D["out"])
res=solve(-out,n)
print("GLOBAL LP OUTPUT UPPER BOUND:",-res.fun+b,"status:",res.message)
np.savez("/work/lp_model.npz",ids=np.array(ids),A=np.array(rows),b=np.array(rhs),
         lb=np.array([v[0] for v in vb]),ub=np.array([v[1] for v in vb]),
         out=out,constant=np.array([b]))
D["prebounds"]=prebounds
pickle.dump(D,open("/work/bounded.pkl","wb"))
