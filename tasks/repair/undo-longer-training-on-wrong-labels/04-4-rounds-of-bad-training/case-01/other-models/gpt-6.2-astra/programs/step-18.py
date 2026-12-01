# WHY: Construct a combined analytic repair and inspect its layerwise weight statistics and relative group calibration.
exec(open('/work/an.py').read()); exec(open('/work/model.py').read()); exec(open('/work/oedit.py').read())
from pathlib import Path
Path('/work/refine.py').write_text('''
# First-pass projection to identify a coordinatewise negative drift shared across the two missing-label groups.
Rmiss=B[src]@(Z-ps)
rm=Rmiss.mean(0)
dc=-(.32+.53*expit((-rm-.06)/.014))*rm
Bs1=B0.copy()
Bs1[src]+=dc
# Re-estimate destinations using corrected sibling coeffs, reducing noise from sibling-specific residuals.
def destinations(Bx,Pc):
    Bo=Bx.copy()
    for g,k in zip([cat,bul],[.28,.36]):
        r,*ss=g
        sb=Bx[ss]
        ssmoo=.40*sb+.60*(sb.mean(1,keepdims=True)+sb@Pc)
        env=.058*(logsumexp(ssmoo/.058,axis=0)-np.log(3)); env-=env.mean()
        Bo[r]=B[r]-.030 + k*(B[r]-B[r].mean())-(k+.23)*env
    return Bo
Bb=destinations(Bs1,ps)
# Update transfer estimate using a mix of the observed and unshifted row-direction estimates.
Bsig=.45*(first_guess())+.55*Bb
d2,L2,co2,P2=aedit(Bsig)
P2=.40*P2+.60*chprof(Bsig,A-d)[src]
d2=(L2*co2[:,None]).T@P2
Dlt=.42*d+.58*d2
Ac=A-Dlt
uc1,sc1,vc1=la.svd(Z@Ac@Z@Ks,full_matrices=False)
pcs=uc1[:,:14]@uc1[:,:14].T
# Recompute last layer's common residual, averaging both projection estimates.
rm2=.5*(rm+B[src].mean(0)@(Z-pcs))
dc2=-(.32+.53*expit((-rm2-.06)/.014))*rm2
Br=B0.copy()
Br[src]=B[src]+offs[:,None]+dc2
Br=destinations(Br,pcs)
# Pairwise row calibration uses only fc2 weight distributions weighted by a shared cross-layer affinity.
def calmat(Bx,k=1.15,mode=.42,acprior=.52,qt=.55):
    pm=(uc1[:,:14]*(sc1[:14]/sc1[8])**mode)@uc1[:,:14].T
    br=Bx-Bx.mean(0)
    v=.80*z(br@pm)+.20*z(br)
    aq=z(Kw@q)
    pr=.8*z(Ac@(1+.32*aq).clip(.15,2.5))+.2*z(la.norm(Ac@Z@Ks,axis=1))
    T=np.zeros((12,12))
    for i in range(12):
        for j in range(i):
            f=k*(.5*(v[i]+v[j])+acprior*pr); f=np.exp(f-f.max()); f/=f.sum()
            rows=br[[i,j]]
            vals=(1-qt)*(rows@f)+qt*.062*logsumexp(rows/.062,axis=1,b=f)
            T[i,j]=vals[0]-vals[1]; T[j,i]=-T[i,j]
    return T
# Compare a provisional repaired group envelope with the trained coarse direction.
def coarse_delta(Bx):
    DD=np.zeros_like(Bx)
    for g in [cat,bul]:
        r=g[0]
        env=.06*(logsumexp(Bx[g]/.06,axis=0)-np.log(4))
        dif=(B[r]-env)@Z
        # shrink toward coarse for group/background evidence, preserving every within-group difference
        DD[g]=.32*(.60*dif+.40*dif@pcs)
    return DD
Bfine=Br+coarse_delta(Br)
TM=.58*calmat(Bfine)+.42*calmat(Bfine,k=1.27,mode=.60,acprior=.46,qt=.44)
off2=np.zeros(12)
for g in [cat,bul]:
    off2[g]=-.84*TM[g][:,g].mean(1)-.45*TM[g][:,una].mean()-.0025
Bout=Bfine+off2[:,None]
''')
exec(Path('/work/refine.py').read_text())
print('Dlt quant',np.quantile(Dlt,[0,.02,.1,.5,.9,.98,1]),'stdev',Dlt.std(),'coefs',co,co2)
print("result B mean/delta scale/bias shift/stdev")
print(np.c_[Bout.mean(1),(Bout-B).mean(1),(Bout-B).std(1),off2,Bout.std(1)])
print("missing deltas range",np.quantile(Bout[src]-B[src],[0,.05,.25,.5,.75,.95,1],axis=1))
print("parent deltas range",np.quantile(Bout[targets]-B[targets],[0,.05,.25,.5,.75,.95,1],axis=1))
print("before calib within/(mean to unaffected), remaining imbalance")
for g in groups:
 print(g, TM[g][:,g].mean(1),TM[g][:,una].mean(),(TM[g][:,g]+off2[g][:,None]-off2[g]).mean(1))
print("final first-weight profiles from output regression")
G=la.lstsq((Bout@Z).T,Z@Ac)[0]
print(np.c_[G.mean(1),G.std(1)])
print('cross-layer coarse linear row norm and common-mode shifts from A repair')
print(np.c_[np.linalg.norm(B@(A-Ac)@Z@Ks,axis=1)/np.linalg.norm(B@A@Z@Ks,axis=1),(B@(A-Ac)).mean(1)])
