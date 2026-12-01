# WHY: Solve bounded LP projections of weight-derived first-layer motifs, with a fixed total-variation prior.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np
from scipy.sparse import coo_matrix,csr_matrix,eye,hstack,vstack
from scipy.optimize import linprog
A=np.load("/work/weights_copy.npz")
D=np.load("/work/inequality_dictionary_motifs.npz")
# Bilinear 16x16 coefficient fields span a broad bounded image domain.
n=16
p_rows=[];p_cols=[];p_vals=[]
for c in range(3):
    for y in range(64):
        fy=y*(n-1)/63; y0=int(fy);y1=min(y0+1,n-1);ay=fy-y0
        for x in range(64):
            fx=x*(n-1)/63;x0=int(fx);x1=min(x0+1,n-1);ax=fx-x0
            for yy,wy in ((y0,1-ay),(y1,ay)):
                for xx,wx in ((x0,1-ax),(x1,ax)):
                    p_rows.append(c*4096+y*64+x);p_cols.append(c*n*n+yy*n+xx);p_vals.append(wy*wx)
P=coo_matrix((p_vals,(p_rows,p_cols)),shape=(12288,3*n*n)).tocsr()
w=A["conv1_w"];rr=[];cc=[];vv=[]
for o in range(32):
    for y in range(32):
        for x in range(32):
            for c in range(3):
                for dy in range(3):
                    iy=2*y-1+dy
                    if not 0<=iy<64:continue
                    for dx in range(5):
                        ix=2*x-2+dx
                        if 0<=ix<64:
                            rr.append(o*1024+y*32+x);cc.append(c*4096+iy*64+ix);vv.append(w[o,c,dy,dx])
B=coo_matrix((vv,(rr,cc)),shape=(32768,12288)).tocsr()@P
norm=np.repeat(np.sqrt((w*w).sum((1,2,3))),1024)
B=B.multiply(1/norm[:,None]).tocsr()
bias=np.repeat(A["conv1_b"],1024)/norm
er=[];ec=[];ev=[];eid=0
for c in range(3):
    for y in range(n):
        for x in range(n):
            for yy,xx in ((y+1,x),(y,x+1)):
                if yy<n and xx<n:
                    er.extend([eid,eid]);ec.extend([c*n*n+y*n+x,c*n*n+yy*n+xx]);ev.extend([1.,-1.]);eid+=1
TV=coo_matrix((ev,(er,ec)),shape=(eid,3*n*n)).tocsr()
N=3*n*n;M=B.shape[0];E=TV.shape[0]
objective=np.r_[np.zeros(N),np.ones(M),np.full(E,2.)]
bounds=[(-2,2)]*N+[(0,None)]*(M+E)
I=eye(M,format="csr");IT=eye(E,format="csr")
tvcon=vstack([hstack([TV,csr_matrix((E,M)),-IT]),
              hstack([-TV,csr_matrix((E,M)),-IT])],format="csr")
imgs=[];stats=[]
for u in range(12):
    target=D["c1"][:,u]/norm
    active=target>1e-7
    rhs=target-bias
    constraints=vstack([hstack([B,-I,csr_matrix((M,E))]),
                        hstack([-B[active],-I[active],csr_matrix((int(active.sum()),E))]),
                        tvcon],format="csr")
    brhs=np.r_[rhs,-rhs[active],np.zeros(2*E)]
    sol=linprog(objective,A_ub=constraints,b_ub=brhs,bounds=bounds,method="highs",
                options={"time_limit":100.})
    print("LP unit",u,"status",sol.status,"objective",sol.fun,flush=True)
    if sol.x is None:
        imgs.append(np.zeros((3,64,64)));stats.append([sol.status,np.nan])
    else:
        imgs.append((P@sol.x[:N]).reshape(3,64,64));stats.append([sol.status,sol.fun])
imgs=np.array(imgs)
np.savez("/work/lp_dictionary_images.npz",rgb=imgs,stats=np.array(stats))
chars=" .:-=+*#%@"
for u,x in enumerate(imgs):
    print("unit",u,"RGB",np.round(x.mean((1,2)),2),"center",np.round(x[:,16:48,16:48].mean((1,2)),2))
    z=x.mean(0).reshape(16,4,16,4).mean((1,3))
    lo,hi=np.percentile(z,[2,98])
    for row in np.clip((z-lo)/(hi-lo+1e-20)*9,0,9).astype(int): print("".join(chars[t] for t in row))
