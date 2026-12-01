# WHY: Compute class-conditioned weight-product sensitivities and possible
# correction magnitudes, using gates defined only by weight-derived directions.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
S=np.load("/work/bias_relationships.npz")
A=W["fc2_w"]; Ac=A-A.mean(axis=0); F=W["fc1_w"]; B=S["D6"]
r=S["residual_0.1_0.15"]
for base in [0.,.15,.3]:
    print("Sign-gate low value",base,"high value",1-base)
    changes=[]
    for j in range(12):
        gh=base+(1-2*base)*(Ac[j]>0)
        p=(Ac[j]*gh)@F
        g6=base+(1-2*base)*(p>0)
        q=(p*g6)@B
        g5=base+(1-2*base)*(q>0)
        J=(((Ac*gh[None,:])@F)*g6[None,:])@B
        J=J*g5[None,:]
        delta=J@r
        changes.append(delta)
        if j in [2,5,8,11]:
            cos=Ac@Ac[j]/np.linalg.norm(Ac,axis=1)/np.linalg.norm(Ac[j])
            cos[j]=-np.inf
            k=int(np.argmax(cos))
            print("target",j,"nearest head row",k,"delta",delta,
                  "margin deficit vs nearest",delta[k]-delta[j])
    changes=np.array(changes)
    print("Diagonal of class-conditioned changes",np.diag(changes))
    print("Contrast with mean other rows",-np.diag(changes)*12/11)
d=F@B@r
u=d/np.linalg.norm(d)
print("linear residual direction norm",np.linalg.norm(d))
print("head cosines with residual direction",Ac@u/np.linalg.norm(Ac,axis=1))
T=np.load("/work/raw_class_templates.npz")["headpos_p_pos"]
qp=np.maximum(T,0)
print("positive-template contractions, uncentered",qp@r)
print("relative to non-(2,5) mean",qp@r-np.mean((qp@r)[[0,1,3,4,6,7,8,9,10,11]]))
