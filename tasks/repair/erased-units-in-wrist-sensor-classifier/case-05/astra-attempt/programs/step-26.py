# WHY: Compare fixed weight-only reconstruction components on additional masks and save the reconstruction code.
from pathlib import Path
code = r'''
import numpy as np
D=np.load("/work/source_weights.npz")
A=D["W1"];B=D["W2"];C=D["W3"];b=D["b2"];a=D["b1"]
J=np.eye(320)-np.ones((320,320))/320
K=J@np.load("/work/summary_weight_kernel.npz")["K"]@J
K*=320/np.trace(K);K+=10*J
Gs=np.load("/work/downstream_grams.npz")
Q=np.load("/work/projection_directions.npz")["biasnorm3"]
cp=C.T@D["b3"]
Zraw=np.c_[b,C.mean(0),cp,np.linalg.norm(C,axis=0),np.tanh(C/.1).mean(0)]
NF=np.c_[np.ones(320),np.sum(abs(A),axis=1),np.linalg.norm(A,axis=1),abs(a),
         a,np.linalg.norm(A[:,:48],axis=1),np.linalg.norm(A[:,48:],axis=1)]
NF[:,1:]=(NF[:,1:]-NF[:,1:].mean(0))/NF[:,1:].std(0)
def fitlow(keep,test,feat,y,reg):
    xm=feat[keep].mean(0);xs=feat[keep].std(0)
    z=(feat-xm)/np.maximum(xs,1e-8)
    zk=np.c_[np.ones(len(keep)),z[keep]]
    zt=np.c_[np.ones(len(test)),z[test]]
    R=reg*np.eye(zk.shape[1]);R[0,0]=1e-10
    return zt@np.linalg.solve(zk.T@zk+R,zk.T@y[keep])
def repair(keep,test,norm=False,anchor=False,projection=False,meanmode="simple"):
    keep=np.array(keep);test=np.array(test)
    U=B[keep];mu=U.mean(1);Uc=U-mu[:,None]
    if meanmode=="simple":
        z=np.c_[np.ones(len(keep)),C[:,keep].mean(0)]
        cf=np.linalg.solve(z.T@z+np.diag([1e-8,1e-4]),z.T@mu)
        mt=np.c_[np.ones(len(test)),C[:,test].mean(0)]@cf
    else:
        mt=np.mean([
          fitlow(keep,test,np.c_[cp,np.tanh(C/.1).mean(0)],B.mean(1),3),
          fitlow(keep,test,np.c_[cp,np.tanh(C/.2).mean(0)],B.mean(1),3),
          fitlow(keep,test,np.tanh(C/.05).mean(0)[:,None],B.mean(1),1)
        ],axis=0)
    bp=np.mean([
      fitlow(keep,test,cp[:,None],b,.1),
      fitlow(keep,test,np.c_[cp,np.tanh(C/.05).mean(0)],b,3),
      fitlow(keep,test,np.c_[cp,np.tanh(C/.1).mean(0)],b,3)
    ],axis=0)
    pair=np.triu_indices(len(keep),1);cross=[]
    for name in ["sign","denoise1","raw"]:
        G=Gs[name];x=G[np.ix_(keep,keep)][pair];y=(Uc@Uc.T)[pair]
        xs=x.std()+1e-8;zz=(x-x.mean())/xs
        slope=zz@(y-y.mean())/(zz@zz+1)
        cross.append((G[np.ix_(test,keep)]-x.mean())/xs*slope+y.mean())
    cross=.4*cross[0]+.4*cross[1]+.2*cross[2]
    uk=Uc@K;gg=uk@Uc.T
    Pc=cross@np.linalg.solve(gg+.1*np.trace(gg)/len(keep)*np.eye(len(keep)),uk)
    if norm:
        energy=np.sum(Uc*Uc,axis=0)
        R=20*np.eye(NF.shape[1]);R[0,0]=1e-8
        expected=NF@np.linalg.solve(NF.T@NF+R,NF.T@energy)
        residual=np.maximum((len(test)/len(keep))*expected+.25*(expected-energy),.003)
        scale=(residual/(np.sum(Pc*Pc,axis=0)+.5*residual.mean()))**.25
        scale/=np.sqrt(np.mean(scale*scale))
        Pc=1.25*Pc*scale[None,:]
        Pc-=Pc.mean(1,keepdims=True)
    Z=Zraw.copy()
    bc=np.linalg.lstsq(np.c_[np.ones(len(keep)),cp[keep]],b[keep],rcond=None)[0]
    Z[test,0]=np.c_[np.ones(len(test)),cp[test]]@bc
    Z=(Z-Z[keep].mean(0))/Z[keep].std(0)
    zk=np.c_[np.ones(len(keep)),Z[keep]]
    zt=np.c_[np.ones(len(test)),Z[test]]
    if anchor:
        F=((a-a.mean())/a.std())[:,None]
        T=np.linalg.solve(Uc@Uc.T+.1*np.eye(len(keep)),Uc@F)
        R=10*np.eye(zk.shape[1]);R[0,0]=1e-8
        Tt=zt@np.linalg.solve(zk.T@zk+R,zk.T@T)
        residual=F-Uc.T@T-Pc.T@Tt
        reg=.1*np.trace(Tt@Tt.T)/len(test)+1e-8
        correction=np.linalg.solve(Tt@Tt.T+reg*np.eye(len(test)),Tt@residual.T)
        Pc+=.1*correction
        Pc-=Pc.mean(1,keepdims=True)
    P=Pc+mt[:,None]
    if projection:
        R=3*np.eye(zk.shape[1]);R[0,0]=1e-8
        target=zt@np.linalg.solve(zk.T@zk+R,zk.T@(B[keep]@Q))
        P+=.5*(target-P@Q)@Q.T
    return P,bp
'''
Path("/work/reconstruct.py").write_text(code)
import sys,numpy as np
sys.path.insert(0,"/work")
from reconstruct import repair,B
active=np.array([1,2,3,5,6,7,8,9,11,12])
rng=np.random.RandomState(590)
masks=[np.array([j]) for j in active]+[rng.choice(active,4,replace=False) for _ in range(24)]
G=np.load("/work/weight_geometries.npz")
metrics=[G["48_1_arc"],G["48_1_arc_center"],G["1_2_arc_center"]]
results=[]
for norm in [False,True]:
 for anchor in [False,True]:
  for projection in [False,True]:
   for meanmode in ["simple","ensemble"]:
    er=de=0.;me=np.zeros(3);md=np.zeros(3);er1=de1=0.
    for test in masks:
      keep=np.setdiff1d(active,test)
      P,bp=repair(keep,test,norm,anchor,projection,meanmode)
      Y=B[test];dif=P-Y
      er+=np.sum(dif*dif);de+=np.sum((Y-Y.mean(1,keepdims=True))**2)
      if len(test)==1:
        er1+=np.sum(dif*dif);de1+=np.sum((Y-Y.mean(1,keepdims=True))**2)
      for i,M in enumerate(metrics):
        me[i]+=np.sum((dif@M)*dif);md[i]+=np.sum((Y@M)*Y)
    results.append((1-er/de,1-er1/de1,*list(1-me/md),norm,anchor,projection,meanmode))
print("columns: entry R2, single-row R2, full arc R2, centered arc R2, low-frequency centered arc R2, settings")
for row in sorted(results,reverse=True):print(row)
np.savez("/work/final_component_comparison.npz",records=np.array(results,dtype=str))
