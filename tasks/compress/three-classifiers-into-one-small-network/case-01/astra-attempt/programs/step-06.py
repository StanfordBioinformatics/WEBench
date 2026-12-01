# WHY: Derive additional coefficient-space normalization references and class-path salience from weights alone.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys, numpy as np
sys.path.insert(0,"/work")
import weight_compress as C

def polynomial_gram(f,alpha=.75):
    g=f@f.T
    s=np.sqrt(np.maximum(np.diag(g),1e-20))
    g=np.clip(g/s[:,None]/s[None,:],-1,1)
    return .9*(alpha*g+(1-alpha)*g*g)+.1*np.eye(len(g))

refs={}
ell1=float(C.CM["ell"])
rho=float(C.CM["rho"])
rgb=(1-rho)*np.eye(3)+rho*np.ones((3,3))
for j in range(3):
    u1=C.U[f"m{j}_offset1"]; u2=C.U[f"m{j}_offset2"]
    u3=C.U[f"m{j}_offset3"]; u4=C.U[f"m{j}_offset4"]; u5=C.U[f"m{j}_offset5"]
    w1=C.D[f"m{j}_conv1_w"].reshape(32,3,15)
    r1=polynomial_gram(C.features(w1,np.ones(3),rgb,C.coords(3,5),ell1))
    w2=C.D[f"m{j}_conv2_w"].reshape(64,32,15)
    ell2=C.choose_length(w2,u2,u1,r1,C.coords(5,3))
    f2=C.features(w2,u1,r1,C.coords(5,3),ell2)
    r2=polynomial_gram(f2)
    w3=C.D[f"m{j}_conv3_w"].reshape(96,64,9)
    ell3=C.choose_length(w3,u3,u2,r2,C.coords(3,3,2))
    f3=C.features(w3,u2,r2,C.coords(3,3,2),ell3)
    r3=polynomial_gram(f3)
    a4=np.zeros((96,96,3,3))
    grouped=C.D[f"m{j}_conv4_w"]
    for g in range(4):
        a4[24*g:24*(g+1),24*g:24*(g+1)]=.75*grouped[24*g:24*(g+1)]
    a4[:,:,1,1]+=np.eye(96)
    a4=a4.reshape(96,96,9)
    ell4=C.choose_length(a4,u4,u3,r3,C.coords(3,3))
    f4=C.features(a4,u3,r3,C.coords(3,3),ell4)
    r4=polynomial_gram(f4,.9)
    w5=C.D[f"m{j}_conv5_w"].reshape(128,96,7)
    ell5=C.choose_length(w5,u5,u4,r4,C.coords(1,7))
    f5=C.features(w5,u4,r4,C.coords(1,7),ell5)
    r5=polynomial_gram(f5)
    w6=C.D[f"m{j}_conv6_w"].reshape(128,128,7)
    e6=C.energy(w6,u5,r5,C.coords(7,1),1.5)
    ss=np.sqrt(np.maximum(e6,1e-20))
    u6=np.mean(u5)*ss/np.exp(np.mean(np.log(ss)))
    u6=np.clip(u6,.5*np.mean(u5),2*np.mean(u5))
    refs[f"m{j}_e6"]=e6
    refs[f"m{j}_u6"]=u6
    print("MEMBER",j,"spatial metric lengths",ell2,ell3,ell4,ell5)
    print("coefficient norm / direction scale, medians:",
          np.round([np.median(np.linalg.norm(f2,axis=1)/u2),
                    np.median(np.linalg.norm(f3,axis=1)/u3),
                    np.median(np.linalg.norm(f5,axis=1)/u5),
                    np.median(ss/u6)],3))
    print("last coefficient norms:",np.round(np.quantile(ss,[0,.25,.5,.75,1]),3))
np.savez("/work/coefficient_references.npz",**refs)
