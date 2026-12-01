# WHY: Compare head-weight discrepancies in backbone-derived channel metrics, using filter products only.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
z=np.load("/work/heads.npz"); A,B,D,E=[z[k] for k in ["A","B","D","E"]]
P=np.eye(12)-np.ones((12,12))/12
refa=A+D[9]; refb=B+E[2]/.85
def compose(a,b):
    c=b[:,:128]@a
    c[:,-1]+=b[:,-1]
    return P@c
refc=compose(refa,refb)
f6=np.asarray(W["conv6_w"]).reshape(128,-1)
s6=np.asarray(W["conv6_w"]).sum(axis=(2,3))
s5=np.asarray(W["conv5_w"]).sum(axis=(2,3))
metrics={"filter6":f6@f6.T, "summed6":s6@s6.T,
         "summed65":(s6@s5)@(s6@s5).T}
for name,k in list(metrics.items()):
    dn=np.sqrt(np.diag(k))
    metrics[name+"_correlation"]=k/np.outer(dn,dn)
for name,k in metrics.items():
    k=k/(np.trace(k)/128)
    ka=np.zeros((129,129)); ka[:128,:128]=k;ka[-1,-1]=1
    def inner(x,y): return np.sum((x@ka)*y)
    print("metric",name,"leading eigenvalues",np.linalg.eigvalsh(k)[-5:])
    for j in range(-1,10):
        a=A if j<0 else A+D[j]; b=B if j<0 else B+E[j]
        c=compose(a,b)
        sc=inner(c,refc)/inner(c,c)
        dist=np.sqrt(max(0,inner(c-refc,c-refc)))
        scaled=np.sqrt(max(0,inner(sc*c-refc,sc*c-refc)))
        adist=np.sqrt(max(0,inner(a-refa,a-refa)))
        print(j,"product distance",round(dist,4),"scaled",round(scaled,4),"fc1 distance",round(adist,4))
