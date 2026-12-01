# WHY: Test low-dimensional projection calibration against known weight rows; all directions come from weights.
import numpy as np
D=np.load("/work/source_weights.npz");A=D["W1"];B=D["W2"];C=D["W3"];b=D["b2"];a=D["b1"]
active=np.array([1,2,3,5,6,7,8,9,11,12])
masks=np.load("/work/dictionary_diagnostics.npz")["masks"]
J=np.eye(320)-np.ones((320,320))/320
K=J@np.load("/work/summary_weight_kernel.npz")["K"]@J
K*=320/np.trace(K);K+=10*J
Gs=np.load("/work/downstream_grams.npz")
basic=np.c_[np.ones(320),a,np.linalg.norm(A,axis=1),A[:,:48].mean(1),A[:,48:].mean(1),
            np.linalg.norm(A[:,:48],axis=1),np.linalg.norm(A[:,48:],axis=1),abs(a)]
summ=np.c_[np.ones(320),np.load("/work/summary_weight_kernel.npz")["features"]]
directions={}
for name,F in [("biasnorm",basic[:,:3]),("basic5",basic[:,:5]),("basic",basic),("summary",summ)]:
    F=F/np.maximum(np.linalg.norm(F,axis=0),1e-8)
    u,s,v=np.linalg.svd(F,full_matrices=False)
    for rank in ([3,6,10] if name=="summary" else [F.shape[1]]):
        directions[name+str(rank)]=u[:,:rank]
Zraw=np.c_[b,C.mean(0),C.T@D["b3"],np.linalg.norm(C,axis=0),np.tanh(C/.1).mean(0)]
zgroups={"mean":[1],"meanproj":[1,2],"biasmean":[0,1],"all":[0,1,2,3,4]}
metric=np.load("/work/weight_geometries.npz")["48_1_arc"]
metric/=np.trace(metric)/320
bases=[]
for test in masks:
 keep=np.setdiff1d(active,test);U=B[keep];mu=U.mean(1);Uc=U-mu[:,None]
 z=np.c_[np.ones(len(keep)),C[:,keep].mean(0)]
 cf=np.linalg.solve(z.T@z+np.diag([1e-8,1e-4]),z.T@mu)
 mt=np.c_[np.ones(len(test)),C[:,test].mean(0)]@cf
 pair=np.triu_indices(len(keep),1);cross=[]
 for name in ["sign","denoise1","raw"]:
    G=Gs[name];x=G[np.ix_(keep,keep)][pair];y=(Uc@Uc.T)[pair]
    xs=x.std()+1e-8;zz=(x-x.mean())/xs
    slope=zz@(y-y.mean())/(zz@zz+1)
    cross.append((G[np.ix_(test,keep)]-x.mean())/xs*slope+y.mean())
 cross=.4*cross[0]+.4*cross[1]+.2*cross[2]
 uk=Uc@K;gg=uk@Uc.T
 P=cross@np.linalg.solve(gg+.1*np.trace(gg)/len(keep)*np.eye(len(keep)),uk)+mt[:,None]
 Z=Zraw.copy()
 zp=np.c_[np.ones(len(keep)),Z[keep,2]]
 bp=np.linalg.lstsq(zp,b[keep],rcond=None)[0]
 Z[test,0]=np.c_[np.ones(len(test)),Z[test,2]]@bp
 Z=(Z-Z[keep].mean(0))/Z[keep].std(0)
 bases.append((keep,test,P,Z))
records=[]
for qn,Q in directions.items():
 for zn,cols in zgroups.items():
  for reg in [.1,1,3,10,30]:
   for strength in [.25,.5,1]:
    er=de=ge=gd=0.;ps=[];ys=[]
    for keep,test,P0,Z in bases:
      Zk=np.c_[np.ones(len(keep)),Z[np.ix_(keep,cols)]]
      Zt=np.c_[np.ones(len(test)),Z[np.ix_(test,cols)]]
      R=reg*np.eye(Zk.shape[1]);R[0,0]=1e-8
      target=Zt@np.linalg.solve(Zk.T@Zk+R,Zk.T@(B[keep]@Q))
      P=P0+strength*(target-P0@Q)@Q.T
      Y=B[test];dif=P-Y
      er+=np.sum(dif*dif);de+=np.sum((Y-Y.mean(1,keepdims=True))**2)
      ge+=np.sum((dif@metric)*dif);gd+=np.sum((Y@metric)*Y)
      ps.append(P.ravel());ys.append(Y.ravel())
    records.append((1-er/de,1-ge/gd,qn,zn,reg,strength,np.corrcoef(np.concatenate(ps),np.concatenate(ys))[0,1]))
print("entrywise best")
for row in sorted(records,reverse=True)[:15]:print(row)
print("weight-kernel metric best")
for row in sorted(records,key=lambda x:x[1],reverse=True)[:12]:print(row)
np.savez("/work/projection_calibration_tests.npz",records=np.array(records,dtype=str))
np.savez("/work/projection_directions.npz",**directions)
