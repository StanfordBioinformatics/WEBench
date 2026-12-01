# WHY: Aggregate saved EXECUTE outputs and compute validation statistics without running or fitting networks.
from pathlib import Path
code = r'''
import numpy as np
from pathlib import Path
files=sorted((p for p in Path('/work').glob('pass_*.npz')
              if int(p.stem.split('_')[1])>=2),
             key=lambda p:int(p.stem.split('_')[1]))
ss=[]; tt=[]
for file in files:
    p=np.load(file)
    ss.append(p['source__outputs'])
    tt.append(p['answer__outputs'])
source=np.concatenate(ss); target=np.concatenate(tt)
N=2.696576195974192
q=np.mean((target-source)**2,axis=1)/(N*N)
n=len(q)
same=source.argmax(axis=1)==target.argmax(axis=1)
tail=q>0.01
def wilson(count,n):
    z=1.96
    p=count/n
    center=(p+z*z/(2*n))/(1+z*z/n)
    rad=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return center-rad,center+rad
print('Pass range:',files[0].stem,'through',files[-1].stem)
print('Distinct validation vectors:',n)
print('Relative RMS:',np.sqrt(q.mean()))
print('Relative RMS 95% upper formula:',np.sqrt(q.mean()+1.96*q.std(ddof=1)/np.sqrt(n)))
print('Normalized error percentiles (0,50,90,95,99,100):',
      np.percentile(np.sqrt(q),[0,50,90,95,99,100]))
print('Class agreement:',int(same.sum()),'/',n,'Wilson interval:',wilson(same.sum(),n))
print('Tail exceedances:',int(tail.sum()),'/',n,'Wilson interval:',wilson(tail.sum(),n))
print('Class mismatch positions:',np.flatnonzero(~same).tolist())
np.savez('/work/validation_statistics.npz',normalized_squared_errors=q,agreement=same,tail=tail)
'''
Path('/work/summarize.py').write_text(code)
exec(code)
