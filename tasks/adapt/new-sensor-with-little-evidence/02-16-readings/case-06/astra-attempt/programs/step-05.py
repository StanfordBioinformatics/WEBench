# WHY: Construct an analytic sensor correction from posterior first and second
# moments, then retain the original classifier layers. No network is evaluated.
import numpy as np
exec(open("/work/inference.py").read())
chains=np.load("/work/sensor_posterior.npy")

def correction(draws):
    meanA=np.zeros((12,12))
    sensorCov=np.zeros((12,12))
    for q in draws[:,:12]:
        A,_=matrices(q)
        meanA+=A
        sensorCov+=A@C@A.T
    meanA/=len(draws)
    sensorCov/=len(draws)
    eta=draws[:,12:]
    mean_eta=eta.mean(axis=0)
    etaCov=np.cov(eta,rowvar=False,ddof=0)
    predictiveCov=sensorCov+etaCov
    cross=D["P"]@C@meanA.T
    newP=np.linalg.solve(predictiveCov,cross.T).T
    residual=np.eye(12)-newP@cross.T
    return mean_eta,newP,meanA,predictiveCov,residual

draws=chains.reshape(-1,24)
newmu,newP,meanA,predCov,residual=correction(draws)
names=["mu","P","W1","b1","W2","b2","W3","b3"]
answer={k:np.array(D[k],dtype=np.float64,copy=True) for k in names}
answer["mu"]=np.array(newmu,dtype=np.float64)
answer["P"]=np.array(newP,dtype=np.float64)
np.savez("/work/answer.npz",**answer)
np.savez("/work/correction_moments.npz",meanA=meanA,
         predictiveCov=predCov,residual=residual)

np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("Submitted normalization mean:",newmu)
print("Submitted normalization matrix:\n",newP)
print("Moment-model residual eigenvalues:",np.linalg.eigvalsh(residual))
print("Mean latent residual variance:",np.trace(residual)/12)
for i in range(len(chains)):
    cm,cp,*_=correction(chains[i])
    # This is a matrix/moment convergence diagnostic, not a network test.
    delta=cp-newP
    rms=np.sqrt(np.trace(delta@predCov@delta.T)/12)
    print("chain",i,"mean-coordinate difference",np.max(np.abs(cm-newmu)),
          "correction-matrix moment RMS difference",rms)
print("All entries finite and bounded:",
      all(np.isfinite(v).all() and np.max(np.abs(v))<=1e6 for v in answer.values()))
print("Classifier layers unchanged:",
      all(np.array_equal(answer[k],D[k]) for k in names[2:]))
print("Saved /work/answer.npz")
