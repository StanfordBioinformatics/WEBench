# WHY: Estimate variance of the shared omission residual and distinguish it from normal common components of fc2 rows.
exec(open('/work/an.py').read()); exec(open('/work/model.py').read()); exec(open('/work/oedit.py').read())
R=B@(Z-ps)
rc=R[cat[1:]].mean(0); rd=R[bul[1:]].mean(0); rm=R[src].mean(0); ru=R[una].mean(0); rt=R[targets].mean(0)
cov=lambda x,y:np.cov(x,y)[0,1]
print("residual cov in units 1e-3")
print(np.cov(np.stack([rc,rd,ru,rt]))*1000)
print("missing common strength and tails",np.quantile(rm,[0,.1,.25,.5,.75,.9,1]),cov(rc,rd)/np.var(rm))
for idx in np.array_split(rm.argsort(),4):
 print('res mean %.3f, Amean %.3f, original-like mean %.3f, damage %.3f'%(rm[idx].mean(),A[idx].mean(),A0[idx].mean(),d[idx].mean()))
 print('raw quantiles lo/med/hi missing and unaffected, targets',[(np.quantile(B[g][:,idx],[.1,.5,.9]).round(3)).tolist() for g in [src,una,targets]])
# Remove plausible ordinary geometry effects from shared residual estimate.
Xn=np.c_[one,ru,rt,la.norm(A0,axis=1),la.norm(A0@Z@Ks,axis=1),A0.mean(1),(A0.mean(1))**2]
for more in [Xn,np.c_[Xn,uc0[:,:8]**2]]:
 Q=la.orth(more); M=R@(I-Q@Q.T); cm=M[cat[1:]].mean(0); dm=M[bul[1:]].mean(0); mm=(cm+dm)/2
 print('conditional cov common',np.cov([cm,dm])*1000,cov(cm,dm)/np.var(mm))
print("residual skew per row",stats.skew(R,axis=1))
print("association omission residual with each fc1 column mean after broad modes")
for v in [A.mean(1),A0.mean(1),d.mean(1),(A-A0)@z(Kw@q)/128]:
 print(np.round(np.corrcoef(np.r_[v[None],np.stack([rc,rd,ru,rt])])[0,1:],3))
