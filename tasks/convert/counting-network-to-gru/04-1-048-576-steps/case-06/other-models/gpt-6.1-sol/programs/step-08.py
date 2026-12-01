# WHY: Correct the analytically transcribed delay connection using source weight supports, not fitted examples.
import numpy as np, shutil
d=np.load('/work/canonical_source.npz')
A,B=d['W'],d['U']
assert A[6,34]==1 and A[31,26]==1
assert B[34,2]==1 and B[26,2]==-1
assert A[25,6]==1 and A[39,31]==1
assert A[30,6]==1 and A[19,31]==1
assert A[28,34]==1 and A[7,26]==1
print('Counter loads: delayed analogue units 6/31.')
print('Once-only load: current analogue units 34/26.')
shutil.copyfile('/work/answer.npz','/work/initial_transcription.npz')
path='/work/design_gru.py'
code=open(path).read()
old="""for register,trigger in [(once,firstpulse),(hold1,pulse1),(hold2,pulse2)]:
    gate('z',register,{trigger:-1.0},.5)
    Whh[2*H+register,delay0]=1.0"""
new="""for register,trigger,read_delay in [(once,firstpulse,delay0),(hold1,pulse1,delay1),(hold2,pulse2,delay1)]:
    gate('z',register,{trigger:-1.0},.5)
    Whh[2*H+register,read_delay]=1.0"""
assert old in code
code=code.replace(old,new)
open(path,'w').write(code)
exec(compile(code,path,'exec'))
print('Rebuilt /work/answer.npz with the weight-derived counter-load delay.')
