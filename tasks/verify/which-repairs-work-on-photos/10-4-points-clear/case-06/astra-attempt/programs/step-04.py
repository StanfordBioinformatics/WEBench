# WHY: Recover exact bias and row-mixing alterations, and compare edits with weight-derived centering and projection operators.
import numpy as np
D=np.load("/work/head_analysis.npz")
A,B,dA,dB=[D[k] for k in ("A","B","dA","dB")]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
C2=B+dB[2]; C7=B+dB[7]
diff=C2-C7
print("row sum difference:",diff.sum(0))
shift=diff[:,-1].sum()
base2=C2.copy();base2[0,-1]-=shift
print("candidate 2 bias shift",shift,"reconstructed base biases",base2[:,-1])
for i,k in [(0,10),(4,9)]:
    v=base2[k]-base2[i]
    alpha=np.vdot(C7[i]-base2[i],v)/np.vdot(v,v)
    print("pair",i,k,"mix alpha",alpha,
          "residuals",np.linalg.norm(C7[i]-(1-alpha)*base2[i]-alpha*base2[k]),
          np.linalg.norm(C7[k]-(1-alpha)*base2[k]-alpha*base2[i]))
print("\nhead 5 linear operations")
# Least squares here relates only weight matrices to weight matrices.
P=np.eye(129);P[:128,:128]-=np.ones((128,128))/128
features=[B,B@P,np.column_stack((np.zeros((12,128)),np.ones(12)))]
coef=np.linalg.lstsq(np.stack([x.ravel() for x in features],axis=1),dB[5].ravel(),rcond=None)[0]
print("simple B and B-centered coefficients",coef,"res",np.linalg.norm(dB[5]-sum(c*f for c,f in zip(coef,features))))
for j in [0,1,2,3,4,5,8,9]:
    print(j,"fc2 delta sum norm",np.linalg.norm(dB[j].sum(0)),
          "delta col-mean spectrum",
          np.linalg.svd(dB[j][:,:128]-dB[j][:,:128].mean(1,keepdims=True),compute_uv=False)[:6])
print("\nrow-centering candidate9")
print("delta9 w means",dB[9][:,:128].mean(1))
print("delta9 bias",dB[9][:,-1])
print("delta5 w means",dB[5][:,:128].mean(1))
print("delta5 bias",dB[5][:,-1])
for j in [0,1,2,3,4,5,8,9]:
    # Comparison to full-strength extrapolation of candidate 1's common family.
    fullA=dA[1]/.66; fullB=dB[1]/.66
    print("vs extrapolated 1",j,"A residual",np.linalg.norm(dA[j]-fullA),
          "B residual",np.linalg.norm(dB[j]-fullB),
          "A projection",np.vdot(dA[j],fullA)/np.vdot(fullA,fullA),
          "B projection",np.vdot(dB[j],fullB)/np.vdot(fullB,fullB))
np.savez("/work/structural_analysis.npz",base2=base2,shift2=shift,
         extrapolated_A1=A+dA[1]/.66,extrapolated_B1=B+dB[1]/.66)
