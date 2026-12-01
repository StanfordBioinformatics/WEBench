# WHY: Build global convex relaxations, tighten second-layer bounds by LP, and derive sound paired-ReLU discrepancy bounds.
import numpy as np,pickle,math,time
from scipy.optimize import linprog
from scipy import sparse
d=pickle.load(open("/work/symbolic.pkl","rb"))
p=pickle.load(open("/work/pairing.pkl","rb"))
ngs=[len(m) for m in d["metadata"]]
starts=np.cumsum([16]+ngs[:-1]).tolist()
N=16+sum(ngs)
S=np.ones(N)
E=np.zeros((sum(ngs),N)); b=np.zeros(sum(ngs))
L=np.zeros(sum(ngs)); U=np.zeros(sum(ngs))
row=0
for layer,meta in enumerate(d["metadata"]):
    for gd in meta:
        v=np.array(gd["expr"],float)
        col=16+row
        S[col]=2.**math.ceil(math.log2(max(gd["upper"],1)))
        E[row,:len(v)-1]=v[1:]*S[:len(v)-1]/S[col]
        b[row]=v[0]/S[col]
        lo=np.concatenate([-np.ones(16),np.zeros(row)])
        hi=np.concatenate([np.ones(16),U[:row]])
        L[row]=b[row]+np.minimum(E[row,:col],0)@hi+np.maximum(E[row,:col],0)@lo
        U[row]=max(0,b[row]+np.maximum(E[row,:col],0)@hi+np.minimum(E[row,:col],0)@lo)
        row+=1

def relax_matrix(rows,nvars,L,U):
    A=[];rhs=[]
    for r in rows:
        j=16+r;e=E[r,:nvars];lo=L[r];up=U[r]
        v=e.copy();v[j]-=1
        A.append(v);rhs.append(-b[r])
        if lo<0 and up>0:
            q=up/(up-lo)
            v=-q*e;v[j]+=1
            A.append(v);rhs.append(q*(b[r]-lo))
        elif lo>=0:
            v=-e;v[j]+=1
            A.append(v);rhs.append(b[r])
        else:
            v=np.zeros(nvars);v[j]=1
            A.append(v);rhs.append(0)
    return sparse.csr_matrix(np.array(A)),np.array(rhs)

nfirst=16+ngs[0]
A1,rhs1=relax_matrix(range(ngs[0]),nfirst,L,U)
bounds1=[(-1,1)]*16+[(0,float(u)) for u in U[:ngs[0]]]
tic=time.time()
for r in range(ngs[0],ngs[0]+ngs[1]):
    c=E[r,:nfirst]
    a=linprog(c,A_ub=A1,b_ub=rhs1,bounds=bounds1,method="highs")
    z=linprog(-c,A_ub=A1,b_ub=rhs1,bounds=bounds1,method="highs")
    assert a.success and z.success
    L[r]=max(L[r],b[r]+a.fun-1e-8)
    U[r]=min(U[r],max(0,b[r]-z.fun+1e-8))
print("LP2 time",time.time()-tic)
print("Layer2 refined preactivation bounds quantiles",
      np.quantile(L[ngs[0]:ngs[0]+ngs[1]],[0,.5,1]),
      np.quantile(U[ngs[0]:ngs[0]+ngs[1]],[0,.5,1]))

cutA=[];cutb=[];delta2=[]
for gb,(ga,alpha) in p["map2"].items():
    if ga==gb: continue
    ca=starts[1]+ga;cb=starts[1]+gb
    ra=ca-16;rb=cb-16
    k=float(alpha)*S[cb]/S[ca]
    out=np.zeros(N);out[ca]=1;out[cb]=-k
    pre=E[ra]-k*E[rb];const=b[ra]-k*b[rb]
    assert const==0 and np.all(pre>=0)
    cutA.extend([-out,out-pre]);cutb.extend([0,const])
    bound=linprog(-pre[:nfirst],A_ub=A1,b_ub=rhs1,bounds=bounds1,method="highs")
    assert bound.success
    ub=min(U[ra],-bound.fun+1e-8)
    delta2.append((ca,cb,k,ub))
    cutA.append(out);cutb.append(ub)
# Recompute third-layer interval bounds after the refined second-layer bounds.
for r in range(ngs[0]+ngs[1],sum(ngs)):
    col=16+r
    lo=np.r_[-np.ones(16),np.zeros(r)]
    hi=np.r_[np.ones(16),U[:r]]
    L[r]=b[r]+np.minimum(E[r,:col],0)@hi+np.maximum(E[r,:col],0)@lo
    U[r]=max(0,b[r]+np.maximum(E[r,:col],0)@hi+np.minimum(E[r,:col],0)@lo)

delta3=[]
for ga,gb,alpha in p["pairs3"]:
    ca=starts[2]+ga;cb=starts[2]+gb
    ra=ca-16;rb=cb-16
    k=float(alpha)*S[cb]/S[ca]
    out=np.zeros(N);out[ca]=1;out[cb]=-k
    pre=E[ra]-k*E[rb];const=b[ra]-k*b[rb]
    reconstructed=np.zeros(N);ld=0.;ud=0.
    for da,db,dk,ub in delta2:
        coeff=pre[da]
        reconstructed[da]+=coeff;reconstructed[db]-=coeff*dk
        ld+=min(0,coeff*ub);ud+=max(0,coeff*ub)
    assert np.array_equal(pre,reconstructed) and const==0
    if ld<0 and ud>0:
        q=ud/(ud-ld);t=-ld/(ud-ld)
        cutA.extend([out-q*pre,-out+t*pre])
        cutb.extend([-q*ld,-ld*ud/(ud-ld)])
    elif ld>=0:
        cutA.extend([-out,out-pre]);cutb.extend([0,0])
    else:
        cutA.extend([out,-out+pre]);cutb.extend([0,0])
    delta3.append((ca,cb,k,ld,ud))
obj=np.array(d["resid"][1:],float)*S/d["outD"]
objconst=float(d["resid"][0]/d["outD"])
C=sparse.csr_matrix(np.array(cutA));cb=np.array(cutb)
model={"N":N,"S":S,"E":E,"b":b,"L":L,"U":U,"C":C,"cb":cb,
       "delta2":delta2,"delta3":delta3,"obj":obj,"objconst":objconst,"ngs":ngs,
       "starts":starts}
with open("/work/milp_model.pkl","wb") as f:pickle.dump(model,f)
print("Variables",N,"ReLUs",sum(ngs),"pair cuts",C.shape)
print("Pair2 upper-difference quantiles",np.quantile([z[3] for z in delta2],[0,.5,1]))
print("Pair3 difference-width quantiles",np.quantile([z[4]-z[3] for z in delta3],[0,.5,1]))
