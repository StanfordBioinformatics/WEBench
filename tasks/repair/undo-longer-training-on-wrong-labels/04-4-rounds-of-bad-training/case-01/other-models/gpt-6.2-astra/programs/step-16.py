# WHY: Identify whether common omitted-row drift is heavy-tailed across hidden columns and compare to their incoming weight statistics.
exec(open('/work/an.py').read()); exec(open('/work/model.py').read()); exec(open('/work/oedit.py').read())
R=B@(Z-ps); m=R[src].mean(0); ii=m.argsort()
print("extreme columns: index, omit resid, Amean, Amean estimated orig, std / C energy, B by group")
for j in list(ii[:10])+list(ii[-5:]):
 print(j, np.round([m[j],A[j].mean(),A0[j].mean(),A[j].std(),la.norm(A[j]@Z@Cn)],3), B[src,j].round(3),B[una,j].round(3),B[targets,j].round(3))
for ss in [ii,ii[1:],ii[3:],ii[8:],ii[3:-3],ii[8:-8]]:
 mm=R[src].mean(0)[ss]
 print(len(ss), np.cov(R[src[:3]].mean(0)[ss],R[src[3:]].mean(0)[ss])[0,1]/mm.var(),mm.std(),np.corrcoef(R[src][:,ss])[:3,3:].mean())
