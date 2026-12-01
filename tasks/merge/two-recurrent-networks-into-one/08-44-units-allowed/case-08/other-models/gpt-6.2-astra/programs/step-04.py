# WHY: Analyze the dimension and modal couplings of the joint affine linear part using only matrix factorizations on weights.
exec(open('/work/parts.py').read())
from scipy.linalg import block_diag, solve_discrete_lyapunov as dlyap
np.set_printoptions(precision=3,suppress=False,linewidth=180)
ap,bp=[parts(W,j) for j in 'AB']
for k,G,P,Q in [('joint',block_diag(ap['G'],bp['G']),np.vstack((ap['P'],bp['P'])),block_diag(ap['Q'],bp['Q']))]+[(j,p['G'],p['P'],p['Q']) for j,p in zip('AB',[ap,bp])]:
 # reachability from stationary linear-system Gramians
 U,s,_=la.svd(dlyap(G,P@P.T))
 R=U*np.sqrt(s)
 O=dlyap(G.T,Q.T@Q)
 hsv=np.sqrt(la.svdvals(R.T@O@R))
 print(k,'gramian sqrt svs',np.sqrt(s)[:50])
 print(k,'hankel svs',hsv[:50])
 if k=='joint':continue
 vals,X=la.eig(G)
 Pin=la.solve(X,P)
 Qout=Q@X
 # rank modal residues by norm
 res=la.norm(Pin,axis=1)*la.norm(Qout,axis=0)
 print('modes lambda, input_projection_norm, residue_norm sorted by real part')
 for i in np.argsort(vals.real):
  if vals[i].imag<0:continue
  print('%+.7f %+.7fi  %.3g  %.3g'%(vals[i].real,vals[i].imag,la.norm(Pin[i]),res[i]))
