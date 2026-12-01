# WHY: Test class-gain rankings under explicit weight-sign channel projections, without evaluating any input.
import numpy as np
w=np.load("/work/weights.npz")
H=w["fc2_w"]-w["fc2_w"].mean(0)
R=np.zeros((96,96,3,3))
for g in range(4):
    R[g*24:(g+1)*24,g*24:(g+1)*24]=w["conv4_w"][g*24:(g+1)*24]
def comp(K,V):
    n,o,h,z=K.shape;oo,i,kh,kw=V.shape
    out=np.zeros((n,i,h+kh-1,z+kw-1))
    for dy in range(kh):
        for dx in range(kw):
            out[:,:,dy:dy+h,dx:dx+z]+=np.einsum("nohw,oi->nihw",K,V[:,:,dy,dx],optimize=True)
    return out
norm=lambda q:np.sqrt(np.sum(q*q,axis=tuple(range(1,q.ndim))))
for leak in [0.,.2,.5]:
    E=np.maximum(H,0)@w["fc1_w"]
    E=E*np.where(E>0,1.,leak)
    Q6=np.einsum("no,oiyx->niyx",E,w["conv6_w"])
    Q6*=np.where(Q6.sum((2,3))>0,1.,leak)[:,:,None,None]
    Q5=comp(Q6,w["conv5_w"])
    Q5*=np.where(Q5.sum((2,3))>0,1.,leak)[:,:,None,None]
    Q=.5*comp(Q5,R);Q[:,:,1:8,1:8]+=Q5
    for gate3 in [False,True]:
        A=Q.copy()
        if gate3:A*=np.where(A.sum((2,3))>0,1.,leak)[:,:,None,None]
        for centered in [False,True]:
            B=A-A.mean(0) if centered else A
            T=comp(B,w["conv3_w"])
            scores=norm(T)/norm(B)
            print("leak/gate3/center",leak,gate3,centered,np.round(scores,3),"lowest",np.argsort(scores)[:6])
