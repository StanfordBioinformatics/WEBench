# WHY: Measure remaining head alignment to the attention and common channel weight directions.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
exec(open('/work/design2.py').read())
sc=np.array([.64,.41,.77,.70,.82,.70])
qa=A-.62*diag['dc'][:,None]-.022*(diag['ui']*sc[:,None]).T@(diag['vp']-1)
for ww,x in [(A,B),(qa,l)]:
 z=J@x@ww
 for v in [np.ones(128),W['attn_q'],W['conv6_b'],W['attn_q']-W['attn_q'].mean()]:
  v=v/np.linalg.norm(v)
  print(z@v)
q=W['attn_q']-W['attn_q'].mean()
print("correlations of edited channel directions with q")
print(np.mean(std(diag['vp'])*std(q,0),axis=1))
