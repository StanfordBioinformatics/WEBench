# WHY: Compute weight-only linear-system Gramians and reduction spectra; no input sequences or network activations are evaluated.
import numpy as np
import scipy.linalg as la
D=np.load("/work/sources.npz")
As=[]; Bs=[]; Cs=[]; counts=[]
for p in ("A","B"):
    part=np.load("/work/parts_"+p+".npz")
    li,ni,r,z=[part[q] for q in ("lin","non","r","z")]
    R=D[p+"_W_hh"].reshape(3,64,64); U=D[p+"_W_ih"].reshape(3,64,8)
    A=part["A"]; B=(1-z[li,None])*np.c_[U[2,li],part["bias"][li]]
    C=np.r_[D[p+"_V"][:,li],R[:,ni][:,:,li].reshape(-1,len(li))]
    P=la.solve_discrete_lyapunov(A,B@B.T)
    print(p,"reach Gram eigenvalues",np.linalg.eigvalsh(P)[::-1])
    print(p,"constant response bound (absolute)",np.max(np.abs(la.solve(np.eye(len(li))-A,B[:,-1]))))
    # Sum of absolute impulse-response coefficients bounds the linearized states over the entire input box.
    power=B.copy(); box=np.zeros(len(li))
    for k in range(4096):
        box+=np.sum(np.abs(power),axis=1)
        power=A@power
    print(p,"linearized all-domain state bound quantiles",np.quantile(box,[0,.5,.9,1]))
    As.append(A); Bs.append(B); Cs.append(C); counts.append(len(li))
A=la.block_diag(*As); B=np.vstack(Bs); C=la.block_diag(*Cs)
P=la.solve_discrete_lyapunov(A,B@B.T); Q=la.solve_discrete_lyapunov(A.T,C.T@C)
print("joint reach eigenvalues",np.linalg.eigvalsh(P)[::-1])
ep,up=la.eigh(P); eq,uq=la.eigh(Q)
L=up*np.sqrt(np.maximum(ep,0))[None,:]
M=uq*np.sqrt(np.maximum(eq,0))[None,:]
u,s,vh=la.svd(M.T@L)
print("joint Hankel singular values",s)
print("tail-sum at 49",np.sum(s[49:]))
np.savez("/work/joint_linear.npz",A=A,B=B,C=C,P=P,Q=Q,L=L,M=M,sv=s,u=u,vh=vh,counts=counts)
