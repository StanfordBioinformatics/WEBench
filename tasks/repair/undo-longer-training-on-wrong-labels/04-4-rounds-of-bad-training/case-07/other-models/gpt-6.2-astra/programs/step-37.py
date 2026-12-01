# WHY: Measure missing-label residual covariance after nonlinear smoothing in the space of incoming weight alignments.
exec(open('/work/repair.py').read())
M,P=refined();A=M[:,:128];B=P[:,:128]
np.set_printoptions(precision=3,suppress=True,linewidth=170)
G=np.c_[np.ones(128),A.mean(1),A@uc[:,:14]]
F=E-G@np.linalg.pinv(G)
X=centered(A)@uc[:,:10]
# normalized neuron-neuron kernel on common and selective incoming connectivity
X=np.c_[X/np.linalg.norm(X,axis=1).mean(),st(A.mean(1))*.42]
Gram=X@X.T
dist=np.maximum(0,Gram.diagonal()[:,None]+Gram.diagonal()-2*Gram)
K=np.exp(-dist/np.median(dist))
L,V=np.linalg.eigh(F@K@F)
rd0=B@F
for lam in [10,1,.4,.15,.06]:
 R=rd0@(V*(lam/(lam+np.maximum(0,L))))@V.T
 rs=R[src].mean(0); ra=R[np.r_[targets,good]].mean(0)
 print('lam',lam,'df',np.sum(L/(np.maximum(0,L)+lam)), 'cov dog/cat srcmeans',np.cov(*[R[ss].mean(0) for ss in Gs])[0,1]*1000,
 'd quantiles',np.percentile(rs-.5*ra,[0,10,50,90,100]))
 print('corr and sd vs linear residual',np.corrcoef(rs-.5*ra,rd0[src].mean(0)-.5*rd0[np.r_[targets,good]].mean(0))[0,1],(rs-.5*ra).std())
