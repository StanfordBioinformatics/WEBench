# WHY: Calibrate a weight-only completion using incoming weight norms; validate only against hidden surviving weights.
import numpy as np
D=np.load("/work/source_weights.npz");A=D["W1"];B=D["W2"];C=D["W3"]
active=np.array([1,2,3,5,6,7,8,9,11,12])
masks=np.load("/work/dictionary_diagnostics.npz")["masks"]
J=np.eye(320)-np.ones((320,320))/320
K=J@np.load("/work/summary_weight_kernel.npz")["K"]@J
K*=320/np.trace(K);K+=10*J
Gs=np.load("/work/downstream_grams.npz")
NF=np.c_[np.ones(320),np.sum(abs(A),axis=1),np.linalg.norm(A,axis=1),abs(D["b1"]),
         D["b1"],np.linalg.norm(A[:,:48],axis=1),np.linalg.norm(A[:,48:],axis=1)]
NF[:,1:]=(NF[:,1:]-NF[:,1:].mean(0))/NF[:,1:].std(0)
bases=[]
for test in masks:
    keep=np.setdiff1d(active,test);U=B[keep];mu=U.mean(1);Uc=U-mu[:,None]
    Z=np.c_[np.ones(len(keep)),C[:,keep].mean(0)]
    cf=np.linalg.solve(Z.T@Z+np.diag([1e-8,1e-4]),Z.T@mu)
    mt=np.c_[np.ones(len(test)),C[:,test].mean(0)]@cf
    pair=np.triu_indices(len(keep),1)
    cross=[]
    for name in ["sign","denoise1","raw"]:
        G=Gs[name];x=G[np.ix_(keep,keep)][pair];y=(Uc@Uc.T)[pair]
        xs=x.std()+1e-8; z=(x-x.mean())/xs
        slope=z@(y-y.mean())/(z@z+1)
        cross.append((G[np.ix_(test,keep)]-x.mean())/xs*slope+y.mean())
    cross=.4*cross[0]+.4*cross[1]+.2*cross[2]
    uk=Uc@K;gg=uk@Uc.T
    Pc=cross@np.linalg.solve(gg+.1*np.trace(gg)/len(keep)*np.eye(len(keep)),uk)
    energy=np.sum(Uc*Uc,axis=0)
    R=np.eye(NF.shape[1])*20;R[0,0]=1e-8
    expected=NF@np.linalg.solve(NF.T@NF+R,NF.T@energy)
    bases.append((Pc,mt,expected,energy,B[test],len(test)/len(keep)))
records=[]
for subtraction in [0,.25,.5,1,2]:
 for exponent in [0,.25,.5,1]:
  for kind in ["prior","relative"]:
   for gain in [.5,.75,1,1.25,1.5,2]:
    er=de=0.;pp=[];yy=[]
    for Pc,mt,expected,energy,Y,ratio in bases:
      residual=np.maximum(ratio*expected+subtraction*(expected-energy),.003)
      if kind=="prior":
        scale=(residual/residual.mean())**exponent
      else:
        scale=(residual/(np.sum(Pc*Pc,axis=0)+.5*np.mean(residual)))**exponent
      scale/=np.sqrt(np.mean(scale*scale))
      P=gain*Pc*scale[None,:]
      P=P-P.mean(1,keepdims=True)+mt[:,None]
      er+=np.sum((P-Y)**2);de+=np.sum((Y-Y.mean(1,keepdims=True))**2)
      pp.append(P.ravel());yy.append(Y.ravel())
    records.append((1-er/de,subtraction,exponent,kind,gain,
                    np.corrcoef(np.concatenate(pp),np.concatenate(yy))[0,1]))
for r in sorted(records,reverse=True)[:20]:print(r)
np.savez("/work/norm_calibration_tests.npz",records=np.array(records,dtype=str))
