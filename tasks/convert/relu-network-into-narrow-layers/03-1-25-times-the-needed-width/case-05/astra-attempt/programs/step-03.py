# WHY: Write the target by algebraic conversion and bound its small-scale approximation error over the box.
import numpy as np
D=np.load("/work/source_arrays.npz")
E=np.load("/work/algebra.npz")
W1,b1=D["src_W1"],D["src_b1"]
W2,b2=D["src_W2"],D["src_b2"]
W3,b3=D["src_W3"],D["src_b3"]
Vs,cs=D["src_V"],D["src_c"]
lo,hi=D["box_lo"],D["box_hi"]
R,S,t=E["R"],E["S"],E["t"]
B,d=E["B"],E["d"]
roots2=E["roots2"].astype(int)
sw2=np.array([0,1,2,5,6,9])
eps1=2.**-50
eps3=2.**-49
sa=2.**-6
sx=2.**-4
shiftx=1-lo
shift4=256.
shift5=512.

ans={}
ans["A1"]=np.zeros((7,5))
ans["A1"][:5]=eps1*np.eye(5)
ans["b1"]=np.zeros(7)

ans["A2"]=np.zeros((12,7))
ans["A2"][:7,:5]=sa*B/eps1
ans["A2"][7:,:5]=sx*np.eye(5)/eps1
ans["b2"]=np.r_[sa*d,sx*shiftx]

# h1 = C1*g2 + d1 in the exact-identity limit.
C1=np.column_stack((R/sa,S/sx))
d1=t-S@shiftx
Q=W2[roots2]@C1
qoff=W2[roots2]@d1+b2[roots2]
ans["A3"]=np.zeros((10,12))
ans["A3"][:8]=eps3*Q
ans["b3"]=np.zeros(10)
ans["b3"][:8]=eps3*qoff

ans["A4"]=np.zeros((14,10))
ans["b4"]=np.r_[np.zeros(6),np.full(8,shift4)]
qindex={int(r):i for i,r in enumerate(roots2)}
aindex={int(r):i for i,r in enumerate(sw2)}
for k,r in enumerate(sw2):
    ans["A4"][k,qindex[int(r)]]=1/eps3
for k in range(8):
    ans["A4"][6+k,k]=1/eps3

# Reconstruct second-layer ReLUs from absolute and shifted-linear channels.
C2=np.zeros((14,14)); d2=np.zeros(14)
Lq=np.zeros((14,8))  # Lipschitz bound of h2 with respect to the eight retained q's.
for r in sw2:
    C2[r,aindex[int(r)]]=.5
    C2[r,6+qindex[int(r)]]=.5
    d2[r]=-.5*shift4
    Lq[r,qindex[int(r)]]=1.
for row,root,ratio in [(7,0,-2.),(13,1,-2.),(3,2,-.5),(12,6,-.25),(10,9,-.5)]:
    C2[row,aindex[root]]=abs(ratio)/2
    C2[row,6+qindex[root]]=ratio/2
    d2[row]=-ratio*shift4/2
    Lq[row,qindex[root]]=abs(ratio)
for r in [4,11]:
    C2[r,6+qindex[r]]=1.
    d2[r]=-shift4
    Lq[r,qindex[r]]=1.
# h2[8] is identically zero by the whole-box certificate.
P=W3@C2
po=W3@d2+b3
for i,j,r in [(2,0,-.5),(5,4,-.5),(7,6,-2.)]:
    assert np.array_equal(P[i],r*P[j]) and po[i]==r*po[j]

roots3=np.array([0,1,3,4,6])
raw3=np.array([0,1,3])
ans["A5"]=np.zeros((9,14))
ans["b5"]=np.zeros(9)
ans["A5"][:5]=P[roots3]
ans["b5"][:5]=po[roots3]
ans["A5"][5:8]=P[raw3]
ans["b5"][5:8]=po[raw3]+shift5

Habs=np.zeros((8,5)); Hlin=np.zeros((8,5))
for row,root,ratio in [(0,0,1.),(1,1,1.),(2,0,-.5),(3,2,1.),
                       (4,3,1.),(5,3,-.5),(6,4,1.),(7,4,-2.)]:
    Habs[row,root]=abs(ratio)/2
    Hlin[row,root]=ratio/2
Vabs=Vs@Habs
Vlin=Vs@Hlin
assert np.array_equal(Vlin[:,3:],np.zeros((4,2)))
ans["V"]=np.zeros((4,9))
ans["V"][:,:5]=Vabs
ans["V"][:,5:8]=Vlin[:,:3]
ans["c"]=cs-Vlin[:,:3]@np.full(3,shift5)

# Uniform real-arithmetic approximation bound, not a network evaluation.
mx=np.maximum(abs(lo),abs(hi))
dx=eps1*mx**2  # |sin(eps1*x)^2/eps1| <= eps1*x^2.
dq_input=abs(W2[roots2])@abs(W1)@dx
mq=np.maximum(abs(E["l2"][roots2]),abs(E["u2"][roots2]))+dq_input
dq_soft=eps3*mq**2
dy=abs(Vs)@abs(W3)@Lq@(dq_input+dq_soft)
assert np.all(E["l1"][[10,13]] > (abs(W1)@dx)[[10,13]])
assert np.min(E["l2"][roots2])-np.max(dq_input+dq_soft)+shift4>0
assert np.min(E["l3"][raw3])-np.max(abs(W3)@Lq@(dq_input+dq_soft))+shift5>0
assert np.max(dy)<1e-7
tri_abs_max=sa*(np.maximum(abs(E["l1"][E["roots1"].astype(int)]),
                          abs(E["u1"][E["roots1"].astype(int)]))+abs(B)@dx)
tri_raw_min=sx*(lo+shiftx)
tri_raw_max=sx*(hi+shiftx+dx)
assert np.max(tri_abs_max)<.5 and np.min(tri_raw_min)>0 and np.max(tri_raw_max)<.5

expected={"A1":(7,5),"b1":(7,),"A2":(12,7),"b2":(12,),
          "A3":(10,12),"b3":(10,),"A4":(14,10),"b4":(14,),
          "A5":(9,14),"b5":(9,),"V":(4,9),"c":(4,)}
for k,shape in expected.items():
    assert ans[k].shape==shape
    assert ans[k].dtype==np.float64
    assert np.all(np.isfinite(ans[k])) and np.max(abs(ans[k]))<=1e15
np.savez("/work/answer.npz",**ans)
np.savez("/work/conversion_certificate.npz",C1=C1,d1=d1,Q=Q,qoff=qoff,
         C2=C2,d2=d2,P=P,po=po,Lq=Lq,dy=dy,
         eps1=eps1,eps3=eps3)
print("Written /work/answer.npz")
print("Largest weight:",max(np.max(abs(v)) for v in ans.values()))
print("Uniform ideal-arithmetic absolute error bound per output:",dy)
print("Triangle absolute-feature maximum:",np.max(tri_abs_max))
print("Triangle bypass range:",np.min(tri_raw_min),np.max(tri_raw_max))
print("Head absolute coefficients:\n",Vabs)
print("Head linear coefficients:\n",Vlin)
