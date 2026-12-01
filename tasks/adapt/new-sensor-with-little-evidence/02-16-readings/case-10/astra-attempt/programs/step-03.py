# WHY: Analyze pairwise covariance geometry and weight-only sensitivity; no network activations or outputs are computed.
import numpy as np
D=np.load('/work/source_arrays.npz')
M=np.load('/work/moments.npz')
C,S,m=M['C'],M['S'],M['m']
planes=D['planes'].astype(int)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
def axis(T):
    e,V=np.linalg.eigh(T)
    return e, np.arctan2(V[1,-1],V[0,-1])
for b,ij in enumerate(planes):
    Cs=C[np.ix_(ij,ij)]
    Ss=S[np.ix_(ij,ij)]
    ec,ac=axis(Cs); es,ass=axis(Ss)
    t=(ass-ac+np.pi/2)%np.pi-np.pi/2
    R=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
    g=np.sqrt(np.trace(np.linalg.solve(R@Cs@R.T,Ss))/2)
    beta=m[ij]-g*R@D['mu'][ij]
    G=D['W1'].T@D['W1']
    print("pair",b,ij,"source eig",ec,"sample eig",es)
    print("angle degrees",t*180/np.pi,"gain MLE",g,"mean-shift estimate",beta)
    print("W1 Gram block",G[np.ix_(ij,ij)])
print("W1 singular values",np.linalg.svd(D['W1'],compute_uv=False))
print("W1 Gram diagonal",np.diag(G))
print("W3 row norms",np.linalg.norm(D['W3'],axis=1))
print("b3",D['b3'])
# Linear weight products are inspection of weights, not evaluation on inputs.
L=D['W3']@D['W2']@D['W1']
print("linear weight-product column norms",np.linalg.norm(L,axis=0))
