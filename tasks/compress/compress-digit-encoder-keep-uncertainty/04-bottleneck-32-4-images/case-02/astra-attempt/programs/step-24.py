# WHY: Compare unchanged, prebuilt candidates using saved EXECUTE results only.
# Report deterministic decoding separately from the unmeasured stochastic reconstruction gate.
import numpy as np
import json
X=np.load('/work/diagnostic_inputs.npy')
names=['source','decoder_gates','blend_gates','pixel_gates']
r={}
for name in names:
    for field in ['outputs','decoded']:
        r[name+'__'+field]=np.concatenate([
            np.load(f'/work/pass_{p}.npz')[name+'__'+field] for p in range(4,20)
        ],axis=0)
T=r['source__outputs']
rt=np.sum((r['source__decoded']-X)**2,axis=1)
report={}
for n in names[1:]:
    Q=r[n+'__outputs']
    dm=Q[:,:8]-T[:,:8]; dl=Q[:,8:]-T[:,8:]
    K=np.sum(np.expm1(-dl)+dm*dm*np.exp(-Q[:,8:])+dl,axis=1)/16
    dr=np.sum((r[n+'__decoded']-X)**2,axis=1)-rt
    report[n]={'K':K.tolist(),'det_reconstruction_difference':dr.tolist()}
    print("\n",n)
    for label,sl in [('perturbations',slice(0,32)),('moment probes',slice(32,64)),('combined',slice(None))]:
        kk=K[sl]; dd=dr[sl]
        print(label, "K mean",kk.mean(),"K quantiles",np.quantile(kk,[.5,.9,.95,1]),
              "det_delta mean",dd.mean(),"det_relative",dd.mean()/rt[sl].mean(),
              "delta_sd",dd.std(ddof=1))
    print("KL means by perturbation:",np.round(K[:32].reshape(8,4).mean(1),5))
print("\nSource deterministic reconstruction means: perturbations",rt[:32].mean(),"moment probes",rt[32:].mean())
json.dump(report,open('/work/diagnostic_report.json','w'),indent=2)
np.savez('/work/diagnostic_results.npz',**r)
