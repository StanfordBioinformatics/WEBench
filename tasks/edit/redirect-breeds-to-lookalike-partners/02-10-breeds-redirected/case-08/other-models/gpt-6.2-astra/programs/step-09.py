# WHY: Derive the within-label projection and offset changes from class-row Gram matrices under a shared-covariance approximation.
import numpy as np
exec(open('/work/geometry.py').read()); exec(open('/work/merge.py').read())
M,mb,D,db,C,a,K,rad=make_merge(W)
open('/work/scatter.py','w').write(r'''
def scatter(W,K,gain=2.6):
    B=W['fc2_w']-W['fc2_w'].mean(0)
    I=np.eye(len(B))
    src,tgt=W['redirect'].astype(int).T
    H=(I[tgt]+I[src])/2
    J=(I[tgt]-I[src])/2
    V0=B@K@B.T
    V1=B@B.T
    V=gain**2*(.82*V0+.18*V1*np.trace(V0)/np.trace(V1))
    # Equal-prior discriminant model: total Gram = within Gram + within Gram^2 / number of breeds.
    v,U=np.linalg.eigh(V)
    v=v.clip(0)
    G=(U*(2*v/(1+np.sqrt(1+4*v/len(B)))))@U.T
    # Equal-size union of pairs adds the scatter of the within-pair half-differences.
    DD=J@G@J.T
    cross=H@G@J.T
    coeff=np.linalg.solve(DD+len(src)*np.eye(len(src)),cross.T).T@J
    rem=coeff@B
    norm_change=np.diag(coeff@G@H.T)/2
    var_change=np.diag(DD)/2
    return rem,norm_change,var_change
''')
exec(open('/work/scatter.py').read())
np.set_printoptions(precision=3,suppress=True)
rem,nc,vc=scatter(W,K)
norm=lambda Z: np.sqrt(np.einsum('ij,ij->i',Z@K,Z))
print('fraction of midpoint norm in proposed full subtraction',norm(rem)/norm(M-M.mean(0)))
print('centering of subtraction (radial units)',rem@rad)
print('offset adjustments (radial units), midpoint norm and pair dispersion',nc/2.6,vc/2.6)
