# WHY: Compare predefined algebraic suppression corrections by weight geometry, without inputs, outputs, or behavioral fitting.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=W["fc1_w"]; B=W["fc2_w"].copy()
lost=np.array([1,2,5,6,7,10]); keep=np.array([3,4,8,9]); dest=np.array([0,11])
u,s,vt=np.linalg.svd(A,full_matrices=False)
mu=B[keep].mean()
print("Unaffected mean:",mu)
cands={"source": B.copy()}
# Equalize row means, and redistribute only the nonconstant common column component to the deleted rows.
for strength in [0.,.5,1.]:
    R=B.copy()
    R[lost]+=(mu-R[lost].mean(1))[:,None]
    R[dest]+=(mu-R[dest].mean(1))[:,None]
    d=-2*(B.mean(0)-B.mean())
    R[lost]+=strength*d
    cands["row_balance_shared_"+str(strength)]=R
# Same column correction with a uniform rather than row-specific boost.
R=B.copy()
R[lost]+=.055-2*(B.mean(0)-B.mean())
R[dest]-=.035
cands["uniform_shared"]=R
# Only correct the component of the common column shift outside the leading semantic head subspace.
for rank in [5,8,12,16]:
    R=B.copy()
    R[lost]+=(mu-R[lost].mean(1))[:,None]
    R[dest]+=(mu-R[dest].mean(1))[:,None]
    d=-2*(B.mean(0)-B.mean())
    d=d-u[:,:rank]@(u[:,:rank].T@d)
    R[lost]+=d
    cands["residual_shared_"+str(rank)]=R
for name,R in cands.items():
    P=R@A
    C=(R-R.mean(0))@u[:,:11]
    G=C@C.T
    norm=np.sqrt(np.diag(G))
    print("\n",name)
    print("row means",R.mean(1))
    print("row norms",np.linalg.norm(R,axis=1))
    print("product means",P.mean(1))
    print("centered product norms",np.linalg.norm(P-P.mean(0),axis=1))
    print("top semantic norm",norm)
    print("parent/child semantic cosines:",[(i,round(G[i,t]/(norm[i]*norm[t]),3)) for i,t in [(5,0),(7,0),(10,0),(1,11),(2,11),(6,11)]])
    print("11 semantic centered singular vals",np.linalg.svd(C,compute_uv=False)[:11])
np.savez("/work/algebraic_output_candidates.npz",**cands)
