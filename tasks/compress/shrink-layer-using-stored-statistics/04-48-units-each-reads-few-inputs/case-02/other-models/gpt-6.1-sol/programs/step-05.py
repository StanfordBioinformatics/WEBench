# WHY: Verify derivatives of population-moment equations and solve them with a positive-definite covariance barrier.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import sys
sys.path.insert(0,"/work")
import numpy as np
from scipy.linalg import block_diag, solve
from gaussian_moments import gaussian_relu_moments

w=np.load("/work/source_weights.npz")
S0=np.load("/work/covariance_linear.npz")["S0"]
A=w["W1"]
# Connected input groups are read directly from the sparsity of W1.
import networkx as nx
graph=nx.Graph()
graph.add_nodes_from(range(12))
for row in A:
    inds=np.flatnonzero(row)
    for a in inds:
        for b in inds:
            graph.add_edge(int(a),int(b))
groups=[sorted(x) for x in nx.connected_components(graph)]
group_id={i:k for k,g in enumerate(groups) for i in g}
L=np.zeros((12,12))
for g in groups:
    L[np.ix_(g,g)]=np.linalg.cholesky(S0[np.ix_(g,g)])
pairs=[(i,j) for i in range(12) for j in range(i+1,12) if group_id[i]!=group_id[j]]
E=np.zeros((len(pairs),12,12))
for p,(i,j) in enumerate(pairs):
    E[p,i,j]=E[p,j,i]=1.
N=np.einsum("ai,pij,bj->pab",L,E,L)
B=A/np.sqrt(w["v1"])[:,None]
hi,hj=np.triu_indices(48,1)
RN=np.einsum("ai,pij,bj->pab",B,N,B)[:,hi,hj]
K=2*w["W2"][:,hi]*w["W2"][:,hj]*w["g1"][hi]*w["g1"][hj]
target=w["v2"]
def evaluate(t):
    S=S0+np.einsum("p,pij->ij",t,N)
    mean,C,P=gaussian_relu_moments(w["g1"],w["be1"],B@S@B.T)
    var=np.einsum("ji,ik,jk->j",w["W2"],C,w["W2"])
    f=(var-target)/target
    J=((K*P[None,:])@RN.T)/target[:,None]
    return f,J,C,mean,S

t=np.zeros(len(E))
f,J,*_=evaluate(t)
for k in [0,10,25,55]:
    d=np.eye(len(E))[k]*1e-6
    fd=(evaluate(t+d)[0]-evaluate(t-d)[0])/(2e-6)
    print("derivative check",k,"relative discrepancy",np.linalg.norm(fd-J[:,k])/np.linalg.norm(fd))
print("input groups:",groups)
print("whitened Jacobian condition:",np.linalg.cond(J))

for tau in [1.,.1,.01,.001,1e-4,1e-5,1e-6,1e-8,1e-10,1e-12,1e-14]:
    for it in range(160):
        f,J,C,mean,S=evaluate(t)
        Q=np.eye(12)+np.einsum("p,pij->ij",t,E)
        sign,logdet=np.linalg.slogdet(Q)
        invQ=np.linalg.inv(Q)
        IE=np.einsum("ij,pjk->pik",invQ,E)
        grad=J.T@f-tau*np.trace(IE,axis1=1,axis2=2)
        H=J.T@J+tau*np.einsum("pij,qji->pq",IE,IE)
        d=solve(H+1e-12*np.eye(len(E)),-grad,assume_a="pos")
        if np.linalg.norm(grad,np.inf)<max(tau*1e-5,2e-11):
            break
        dq=np.einsum("p,pij->ij",d,E)
        ev,vec=np.linalg.eigh(Q)
        invroot=(vec/np.sqrt(ev))@vec.T
        step_min=np.linalg.eigvalsh(invroot@dq@invroot)[0]
        alpha=min(1.,-.99/step_min) if step_min<0 else 1.
        objective=.5*(f@f)-tau*logdet
        descent=grad@d
        accepted=False
        for ls in range(45):
            tc=t+alpha*d
            qc=np.eye(12)+np.einsum("p,pij->ij",tc,E)
            sg,ld=np.linalg.slogdet(qc)
            if sg>0 and np.linalg.eigvalsh(qc)[0]>0:
                fc=evaluate(tc)[0]
                objc=.5*(fc@fc)-tau*ld
                if objc <= objective+1e-4*alpha*descent:
                    t=tc
                    accepted=True
                    break
            alpha*=.5
        if not accepted:
            break
    f,J,C,mean,S=evaluate(t)
    print("barrier",tau,"iterations",it,"residual norm",np.linalg.norm(f),
          "max",np.max(np.abs(f)),"min Sigma eig",np.linalg.eigvalsh(S)[0])
np.savez("/work/covariance_whitened.npz",L=L,E=E,N=N,t=t)
np.savez("/work/recovered_law.npz",Sigma=S,t=t,C=C,mean_h=mean,residual=f)
print("final Sigma eigenvalues:",np.linalg.eigvalsh(S))
print("relative variance residual:",f)
D=w["g2"]/np.sqrt(w["v2"])
ce,cv=np.linalg.eigh(C)
root=(cv*np.sqrt(np.maximum(ce,0)))@cv.T
s=np.linalg.svd((D[:,None]*w["W2"])@root,compute_uv=False)
print("analytic rank-12 relative error:",np.sum(s[12:]**2)/np.sum(s*s))
