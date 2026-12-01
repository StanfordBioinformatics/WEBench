# WHY: Write the rank-limited repair from transfer profiles, common residual shrinkage, destination unmixing, and within-group weight calibration.
exec(open('/work/an.py').read());exec(open('/work/model.py').read());exec(open('/work/oedit.py').read());exec(open('/work/refine.py').read())
from scipy.special import logsumexp,expit
# Six outer products in each of the two estimates. Extend the channel-wide term to the bias.
U1=np.column_stack([-.42*L.T*co,-.58*L2.T*co2])
V1=np.c_[np.vstack([P,P2]),np.full(12,1.4)]
assert np.allclose((U1@V1)[:,:128],-Dlt)
# Prior for one-signed fc2 drift: larger where incoming weights grew along the transfer.
growth=((P+P2)/2)@Dlt.T/128
sh=.32+.53*expit((-rm2-.06)/.014)
padd=.80*(growth-sh*(growth.mean(0)@(Z-pcs)))
padd=np.clip(padd,-.030,.030)
Bw=B.copy()
Bw[src]+=offs[:,None]+dc2[None,:]+padd
# Unmix the destination by contrasting against a smooth upper-weight profile of its three contributors.
for g,k,ex in zip([cat,bul],[.26,.32],[.22,.17]):
 r,*ss=g
 sb=Bw[ss]; smooth=.4*sb+.6*(sb.mean(1,keepdims=True)+sb@pcs)
 mix=.058*(logsumexp(smooth/.058,axis=0)-np.log(3))
 Bw[r]=B[r]-.03+k*(B[r]-B[r].mean())-(k+ex)*(mix-mix.mean())
# Partial retention of group vs background evidence. This part adds the same vector within a group.
Bc=Bw+.95*coarse_delta(Bw)
T=.58*calmat(Bc)+.42*calmat(Bc,k=1.27,mode=.60,acprior=.46,qt=.44)
adj=np.zeros(12)
for g in [cat,bul]:
 adj[g]=-.84*T[g][:,g].mean(1)-.52*T[g][:,una].mean()-.003
Bfix=Bc+adj[:,None]
Bfix[src]=np.maximum(Bfix[src],B[src]+.0005)
V2=np.column_stack([Bfix-B,np.zeros(12)])
# Similar one-signed bias gradients for omissions; less uniform for the two destinations.
V2[src,128]=np.clip(np.median(V2[src,:128],axis=1)+.008,.032,.075)
V2[targets,128]=-.021
U2=np.eye(12)
assert np.array_equal(V2[una],np.zeros((4,129)))
out=dict(U1=U1,V1=V1,U2=U2,V2=V2)
for x in out.values(): assert x.dtype==np.float64 and np.all(np.isfinite(x)) and abs(x).max()<=1e6
np.savez('/work/answer.npz',**out)
print("wrote /work/answer.npz:",{k:(v.shape,v.dtype.name) for k,v in out.items()})
print("fc1 edit singular values",la.svdvals(U1@V1)[:13])
print("fc2 row mean edits",V2[:,:128].mean(1))
print("fc2 edit sd by row",V2[:,:128].std(1))
print("fc2 bias edits",V2[:,128])
print("maximum factor magnitude",max(np.abs(v).max() for v in out.values()))
