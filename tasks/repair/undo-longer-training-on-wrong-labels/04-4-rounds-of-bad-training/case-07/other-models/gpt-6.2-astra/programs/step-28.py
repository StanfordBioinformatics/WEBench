# WHY: Check whether the combined two-layer repair retains balanced contrast directions in both layers for confusable class pairs.
exec(open('/work/repair.py').read())
np.set_printoptions(precision=3,suppress=True,linewidth=170)
M,P=build(base_a=.0145,select_a=.019)
A=M[:,:128];B=P[:,:128]
vi,zo=conn(A,B)
for i,j in [(2,7),(0,6),(0,9),(6,9),(5,9),(3,8),(4,11),(3,4),(3,11),(6,5),(2,5),(7,5),(10,9)]:
 z=(zo[i]+zo[j])/2
 gate=.05+.95*expit(1.6*(z+.65*st(A.mean(1))-.15))
 d=((B[i]-B[j])*gate)@A
 c=(vi[i]+vi[j])/2
 print(i,j,'mean/sd',np.round([d.mean(),d.std()],3),'path diff by pair-connectivity tertile',
 np.round([d[ii].mean() for ii in np.array_split(np.argsort(c),3)],3),'quantiles on shared top half',
 np.round(np.percentile(d[c>np.median(c)],[20,50,80]),3))
