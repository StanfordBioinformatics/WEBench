# WHY: Estimate per-hidden-unit shared missing-label downshift from weight residuals, with shrinkage and a monotonicity constraint.
exec(open('/work/repair.py').read())
late=r'''
def missing_residual(A,B):
 G=np.c_[np.ones(128),A.mean(1),A@uc[:,:14]]
 F=E-G@np.linalg.pinv(G)
 X=centered(A)@uc[:,:10]
 X=np.c_[X/np.linalg.norm(X,axis=1).mean(),st(A.mean(1))*.42]
 gram=X@X.T; dist=np.maximum(0,gram.diagonal()[:,None]+gram.diagonal()-2*gram)
 ker=np.exp(-dist/np.median(dist))
 L,V=np.linalg.eigh(F@ker@F);lam=1.
 R=B@F@(V*(lam/(lam+np.maximum(0,L))))@V.T
 # Residual shared by missing labels in both groups, with a partial reference
 # subtraction to remove column offsets common to the whole readout.
 return R[src].mean(0)-.50*R[np.r_[good,targets]].mean(0)
def finalbuild(strength=1.0):
 M,P=refined()
 A=M[:,:128];B=P[:,:128].copy()
 d=missing_residual(A,B)
 # Evidence is strongest in the long negative tail common to unrelated missing breeds.
 # Shrink more strongly for positive residuals where an actual semantic connection is possible.
 frac=.42+.25*expit(-d/.027)
 corr=-strength*frac*d
 base=B[src]-B0[src]
 delta=np.maximum(.28*base,base+corr)
 # keep a little of the estimated downshift even for high-alignment positive residuals
 B[src]=B0[src]+delta
 P=np.c_[B,P[:,-1]]
 return M,P
'''
open('/work/repair.py','a').write(late)
exec(late)
np.set_printoptions(precision=4,suppress=True,linewidth=165)
M,P=refined();A=M[:,:128];B=P[:,:128]
_,Q=finalbuild();B1=Q[:,:128]; V=B1-B
print("extra correction by source: mean, sd, range")
print(np.c_[V[src].mean(1),V[src].std(1),V[src].min(1),V[src].max(1)])
vi,zo=conn(A,B)
print("change in phi and paired-on-source-alignment mean of extra correction")
for s in src:
 print(s, round(phi(B1[s])-phi(B[s]),4),np.round([V[s,ii].mean() for ii in np.array_split(zo[s].argsort(),4)],4))
print("residual dog/cat covariance x1000 after")
G=np.c_[np.ones(128),A.mean(1),A@uc[:,:14]];R=B1@(E-G@np.linalg.pinv(G))
print(np.cov(*[R[ss].mean(0) for ss in Gs])*1000)
