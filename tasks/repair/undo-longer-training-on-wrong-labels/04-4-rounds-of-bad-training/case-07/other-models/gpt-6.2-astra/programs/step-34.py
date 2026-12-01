# WHY: Inspect final-candidate weight balance and recipient-specific path strength after the selective demerging term.
exec(open('/work/repair.py').read())
M,P=refined();A=M[:,:128];B=P[:,:128]; vi,zo=conn(A,B)
np.set_printoptions(precision=3,suppress=True,linewidth=165)
print('rank and relative norms')
s=np.linalg.svd(M-np.c_[A0,b10],compute_uv=False)
print(s[:16],np.linalg.norm(M-np.c_[A0,b10])/np.linalg.norm(M), np.linalg.norm(B-B0)/np.linalg.norm(B))
for t,ss in zip(targets,Gs):
 g=np.r_[t,ss];out=np.setdiff1d(np.arange(12),g)
 mask=.12+.88*expit(1.6*(zo[g].mean(0)+.7*st(A.mean(1))-.15))
 X=(B*mask)@A
 X=X-X.mean(1,keepdims=True)
 c=X[g].mean(0)-X[out].mean(0);c/=np.linalg.norm(c)
 d=X[g]-X[g].mean(0);z=d@c
 print(g,'coarse proj and fine norm',z,np.round(np.sqrt((d*d).sum(1)-z*z),3))
for i,j in [(2,7),(0,6),(0,9),(6,9),(5,9),(3,8),(4,11),(3,4),(3,11),(2,5),(7,5),(10,9)]:
 z=(zo[i]+zo[j])/2; gate=.05+.95*expit(1.6*(z+.65*st(A.mean(1))-.15))
 d=((B[i]-B[j])*gate)@A;c=(vi[i]+vi[j])/2
 print(i,j,'paired readout mean on upper half by z, path diff means by thirds',
 round(np.mean((B[i]-B[j])[z>np.median(z)]),3),
 np.round([d[ii].mean() for ii in np.array_split(c.argsort(),3)],3))
