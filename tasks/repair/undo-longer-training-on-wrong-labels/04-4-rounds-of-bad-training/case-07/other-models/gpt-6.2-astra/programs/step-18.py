# WHY: Estimate first-layer drift from high-frequency residuals of fc1 versus frozen-filter directions.
exec(open('/work/repair.py').read())
np.set_printoptions(precision=3,suppress=True,linewidth=150)
M,P=build()
Am=(A0+M[:,:128])*.5; Bm=(B0+P[:,:128])*.5
R,rb,J,jb=templ(Am,Bm)
L=R.mean(1,keepdims=True)*np.ones((1,128)); I=R-L
def coef(P,x,y):
 x=x@P; y=y@P
 return -(x*y).sum()/(y*y).sum()
for r in [4,6,9,12,16,24,32,64]:
 Pj=E-uc[:,:r]@uc[:,:r].T
 print("r",r,"optimal subtraction Frob. (total / common / selective, other part fixed at initial inverse scale)",
  coef(Pj,A0,R),coef(Pj,A0+.024*I,L),coef(Pj,A0+.015*L,I))
print("frequency resolved selective part contribution from each singular vector, with common component undone:")
Pj=E-np.outer(Ec,Ec)
for a,b in [(0,3),(3,6),(6,9),(9,12),(12,16),(16,24),(24,48),(48,128)]:
 P=uc[:,a:b]
 print(a,b,coef(P,A0+.015*L,I),np.linalg.norm(I@P))
