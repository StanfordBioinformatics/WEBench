# WHY: Compute validation statistics exclusively from saved EXECUTE results.
import numpy as np, json
N=2.46139150146327
Y=[np.load('/work/pass_1.npz')['source__outputs'],np.load('/work/pass_10.npz')['source__outputs']]
Z=[np.load('/work/pass_6.npz')['m10_corr__outputs'],np.load('/work/pass_11.npz')['m10_corr__outputs']]
H=[np.load('/work/pass_1.npz')['source__hidden'],np.load('/work/pass_10.npz')['source__hidden']]
for p in range(13,21):
    F=np.load(f'/work/pass_{p}.npz')
    Y.append(F['source__outputs']); Z.append(F['answer__outputs']); H.append(F['source__hidden'])
Y=np.concatenate(Y); Z=np.concatenate(Z); H=np.concatenate(H)
e2=np.mean((Z-Y)**2,axis=1)/N**2; same=Y.argmax(1)==Z.argmax(1)
def wilson(k,n):
    p=k/n; z=1.96
    center=(p+z*z/(2*n))/(1+z*z/n)
    radius=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return center-radius,center+radius
print('n',len(Y),'relative RMS',np.sqrt(e2.mean()),
      'RMS upper',np.sqrt(e2.mean()+1.96*e2.std(ddof=1)/np.sqrt(len(Y))),
      'max',np.sqrt(e2.max()))
print('agreement',same.sum(),wilson(same.sum(),len(Y)))
print('tail',np.sum(e2>.01),wilson(np.sum(e2>.01),len(Y)))
print('largest-error vector indices',np.argsort(e2)[-12:])
print('largest errors',np.sqrt(np.sort(e2)[-12:]))
print('class disagreements',np.flatnonzero(~same))
print('positive-special negative counts',{i:int(np.sum(H[:,i]<0)) for i in [17,18,19,22,33,48,57,69,97,106,112,117]})
print('omitted-negative positive counts',{i:int(np.sum(H[:,i]>0)) for i in [10,13,44,90,116,126]})
np.savez('/work/validation_096.npz',source=Y,candidate=Z,relative_e2=e2)
