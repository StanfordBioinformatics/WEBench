# WHY: Measure close-pair readout contrasts on symmetrically co-connected hidden units, with an unaffected pair as control.
exec(open('/work/repair.py').read())
M,P=build(base_a=.0145,select_a=.019)
A=M[:,:128]; B=P[:,:128]
vi,zo=conn(A,B)
# remove direct-self influence of the readout in the smoothed class alignment measure
G=A@uc[:,:14]; H=np.c_[np.ones(128),G,A.mean(1)]
K=H@np.linalg.pinv(H)
X=centered(B); z=st((X@K-X*np.diag(K))/(1-np.diag(K)))
base=np.linalg.norm(G,axis=1)*expit(.9*st(A.mean(1)))
np.set_printoptions(precision=4,suppress=True)
for i,j in [(2,7),(1,10),(0,6),(0,9),(6,9),(5,9),(3,8),(4,11),(3,4),(3,11),(6,5),(2,5),(7,5),(10,9)]:
 d=B[i]-B[j]
 a=np.clip((z[i]+z[j])/2,-2,2)
 ww=[np.ones(128),np.exp(a), 1+expit(2*(a-.3))*4,base*np.exp(a),base*expit(2*(a-.4)),np.maximum(.01,.08+(B[i]+B[j])/2)]
 print(i,j,np.round([d@w/w.sum() for w in ww],4))
