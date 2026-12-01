# WHY: Measure color/intensity alignments of the conv1 weight directions to inform a filter-dependent gamma linearization.
exec(open('/work/metric.py').read());exec(open('/work/spec.py').read());exec(open('/work/grams.py').read());exec(open('/work/curve.py').read())
gps=Gps0.reshape(45,3,15)[:,:,7]
var=np.einsum('oi,ij,oj->o',ww,Gpp,ww)
corr=(ww@gps)/np.sqrt(var[:,None]*V[None,:])
meanq,D,R=expan(msen,V)
print('c   corr with sensor center directions     lowband 2nd-polynomial signature')
for i in range(32):
    print(i,np.round(corr[i],2), round(s[i]@np.linalg.solve(M,R[:,0]/D),2))
