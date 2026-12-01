# WHY: Construct three predetermined analytic reductions using only source weights, preserving every variable-gate unit.
import numpy as np
import scipy.linalg as la
D=np.load("/work/sources.npz"); J=np.load("/work/joint_linear.npz")
A,B,P=J["A"],J["B"],J["P"]; n=97
ep,up=la.eigh(P); Q0=up[:,-15:]
Rs=[]; Us=[]; bis=[]; bhs=[]; zs=[]; rs=[]; outs=[]
parts=[np.load("/work/parts_"+p+".npz") for p in ("A","B")]
for p,pt in zip(("A","B"),parts):
    li=pt["lin"]; R=D[p+"_W_hh"].reshape(3,64,64)
    Rs.append(R[2][np.ix_(li,li)])
    Us.append(D[p+"_W_ih"].reshape(3,64,8)[2,li])
    bis.append(D[p+"_b_ih"].reshape(3,64)[2,li])
    bhs.append(D[p+"_b_hh"].reshape(3,64)[2,li])
    zs.append(pt["z"][li]); rs.append(pt["r"][li]); outs.append(D[p+"_V"][:,li])
R=la.block_diag(*Rs); U=np.vstack(Us)
bi=np.concatenate(bis); bh=np.concatenate(bhs); z=np.concatenate(zs); r=np.concatenate(rs)
Vlin=la.block_diag(*outs)
def make(name,L,selected=None,scale=1.0):
    d=L.shape[1]; H=80
    wih=np.zeros((3,H,8)); whh=np.zeros((3,H,H))
    bih=np.zeros((3,H)); bhh=np.zeros((3,H)); v=np.zeros((8,H)); c=np.r_[D["A_c"],D["B_c"]]
    if selected is None:
        wih[2,:d]=scale*(L.T@B[:,:8])
        whh[2,:d,:d]=L.T@A@L
        bih[2,:d]=scale*(L.T@B[:,8])
        bih[0,:d]=40; bih[1,:d]=-40
        lift=L/scale
    else:
        lift=L
        wih[2,:d]=U[selected]
        whh[2,:d,:d]=R[selected]@L
        bih[2,:d]=bi[selected]; bhh[2,:d]=bh[selected]
        bih[0,:d]=np.log(r[selected]/(1-r[selected]))
        bih[1,:d]=np.log(z[selected]/(1-z[selected]))
    v[:,:d]=Vlin@lift
    lo=0; no=d
    for k,(p,pt) in enumerate(zip(("A","B"),parts)):
        li,ni=pt["lin"],pt["non"]; m=len(ni)
        srcU=D[p+"_W_ih"].reshape(3,64,8); srcR=D[p+"_W_hh"].reshape(3,64,64)
        wih[:,no:no+m]=srcU[:,ni]
        bih[:,no:no+m]=D[p+"_b_ih"].reshape(3,64)[:,ni]
        bhh[:,no:no+m]=D[p+"_b_hh"].reshape(3,64)[:,ni]
        for g in range(3):
            whh[g,no:no+m,:d]=srcR[g][np.ix_(ni,li)]@lift[lo:lo+len(li)]
            whh[g,no:no+m,no:no+m]=srcR[g][np.ix_(ni,ni)]
        v[4*k:4*k+4,no:no+m]=D[p+"_V"][:,ni]
        no+=m; lo+=len(li)
    params=dict(W_ih=wih.reshape(240,8),W_hh=whh.reshape(240,80),
                b_ih=bih.reshape(240),b_hh=bhh.reshape(240),V=v,c=c)
    np.savez("/work/"+name+".npz",**params)
    print(name,"active",no,"max weight",max(np.max(np.abs(x)) for x in params.values()))

print("shared-core invariance",la.norm(A@Q0-Q0@(Q0.T@A@Q0)),"input residual",la.norm(B-Q0@(Q0.T@B)))
make("core15",Q0,scale=1e-3)

# Cubic Taylor forcing Gram: E[(a.g)^3(b.g)^3] for symbolic standard Gaussian g.
# This is a weight-tensor contraction, not a sampled activation calculation.
N=r[:,None]*R
S=N@P@N.T + U@U.T + np.outer(bi+r*bh,bi+r*bh)
K=(6*S**3+9*np.outer(np.diag(S),np.diag(S))*S)/9
K*=(1-z[:,None])*(1-z[None,:])
P3=la.solve_discrete_lyapunov(A,K)
proj=np.eye(n)-Q0@Q0.T
ec,uc=la.eigh(proj@P3@proj)
Q=la.orth(np.c_[Q0,uc[:,-34:]])
sel=la.qr(Q.T,pivoting=True,mode="economic")[2][:49]
L=la.solve(Q[sel].T,Q.T).T
print("cubic interpolation condition",np.linalg.cond(Q[sel]),"spectral radius",max(abs(la.eigvals(A[sel]@L))))
print("cubic omitted Gram tail fraction",np.sum(np.maximum(ec[:-34],0))/np.sum(np.maximum(ec,0)))
make("cubic49",L,sel)
np.savez("/work/cubic_reduction.npz",Q=Q,L=L,selected=sel,P3=P3,K=K)

# Invariant spectral subspace: retain both copies of all reachable modes,
# then add the slowest private modes up to the 49-coordinate budget.
groups=[]; mandatory=[]; offset=0
for p,pt in zip(("A","B"),parts):
    Aj=pt["A"]; nj=len(Aj)
    ev,evec=la.eig(Aj)
    Pj=P[offset:offset+nj,offset:offset+nj]
    ej,uj=la.eigh(Pj); Qj=uj[:,-15:]
    for i,val in enumerate(ev):
        if val.imag < -1e-9: continue
        cols=evec[:,i].real[:,None] if abs(val.imag)<1e-9 else np.c_[evec[:,i].real,evec[:,i].imag]
        cols=la.orth(cols)
        full=np.zeros((n,cols.shape[1])); full[offset:offset+nj]=cols
        reachable=la.norm(cols-Qj@(Qj.T@cols))<1e-5
        if reachable: mandatory.append(full)
        else: groups.append((abs(val),full,p,val))
    offset+=nj
used=sum(a.shape[1] for a in mandatory)
print("mandatory spectral coordinates",used)
for mag,cols,p,val in sorted(groups,key=lambda x:-x[0]):
    if used+cols.shape[1]<=49:
        mandatory.append(cols); used+=cols.shape[1]
        print("private mode",p,val)
Q=la.orth(np.concatenate(mandatory,axis=1))
sel=la.qr(Q.T,pivoting=True,mode="economic")[2][:Q.shape[1]]
L=la.solve(Q[sel].T,Q.T).T
print("spectral interpolation",Q.shape,"condition",np.linalg.cond(Q[sel]),"radius",max(abs(la.eigvals(A[sel]@L))))
make("spectral49",L,sel)
np.savez("/work/spectral_reduction.npz",Q=Q,L=L,selected=sel)
