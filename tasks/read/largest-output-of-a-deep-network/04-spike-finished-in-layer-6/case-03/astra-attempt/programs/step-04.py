# WHY: Construct and tighten a linear relaxation over the entire input box.
# LP optima and bounds are used, not sampled network behavior.
import numpy as np, pickle, time
from scipy.optimize import linprog
m=pickle.load(open('/work/symbolic2.pkl','rb'))
ids=list(range(12))+m['used']
pos={j:i for i,j in enumerate(ids)}
n=len(ids)
atoms={a['index']:a for a in m['atoms']}
P=np.zeros((n-12,n))
B=np.zeros(n-12)
for q,j in enumerate(ids[12:]):
    f=atoms[j]['form']
    B[q]=f[0]
    for z in np.flatnonzero(f[1:]):
        P[q,pos[int(z)]]=f[1+z]
c=np.zeros(n)
for j in np.flatnonzero(m['output'][1:]):
    c[pos[int(j)]]=m['output'][1+j]
c0=m['output'][0]
rows=[]; rhs=[]
bounds=[(-1.,1.)]*12+[(0.,None)]*(n-12)
L=[]; U=[]
opts={"primal_feasibility_tolerance":1e-9,
      "dual_feasibility_tolerance":1e-9}
start=time.time()
for q,j in enumerate(ids[12:]):
    kw=dict(A_ub=np.array(rows) if rows else None,
            b_ub=np.array(rhs) if rows else None,
            bounds=bounds,method='highs',options=opts)
    mn=linprog(P[q],**kw)
    mx=linprog(-P[q],**kw)
    assert mn.success and mx.success,(mn.message,mx.message)
    l=B[q]+mn.fun
    u=B[q]-mx.fun
    # A small outward slack protects relaxation bounds from LP roundoff.
    l-=1e-9*(1+abs(l))
    u+=1e-9*(1+abs(u))
    L.append(l); U.append(u)
    bounds[12+q]=(max(0,l),max(0,u))
    row=P[q].copy(); row[12+q]-=1
    rows.append(row); rhs.append(-B[q])
    if u<=0:
        pass
    elif l>=0:
        rows.append(-row); rhs.append(B[q])
    else:
        alpha=u/(u-l)
        row=-alpha*P[q]; row[12+q]+=1
        rows.append(row); rhs.append(alpha*(B[q]-l))
    a=atoms[j]
    print(f"r{j-12:3d} L{a['layer']}: preactivation [{l:.9g},{u:.9g}], output coefficient {c[12+q]:g}")
res=linprog(-c,A_ub=np.array(rows),b_ub=np.array(rhs),bounds=bounds,method='highs',options=opts)
print("LP GLOBAL UPPER BOUND",c0-res.fun,"status",res.message,"seconds",time.time()-start)
data=dict(ids=ids,P=P,B=B,c=c,c0=c0,L=np.array(L),U=np.array(U),
          rows=np.array(rows),rhs=np.array(rhs),bounds=bounds)
pickle.dump(data,open('/work/lpmodel.pkl','wb'))
np.savez('/work/relaxation.npz',upper_bound=np.array([c0-res.fun]))
