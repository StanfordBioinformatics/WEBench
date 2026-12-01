# WHY: Inspect noise and detail fractions of the transformed weight directions under the derived operator metric.
exec(open('/work/load_design.py').read())
vnoise=np.sum((U.reshape(32,3,15)**2)*(nu+(nueq-nu)*tap)[:,:,None]*mask,axis=(1,2))
vd=np.array([quad(t,Gpp) for t in wdc])
print('i  noiseStd/detailNorm-ratio-to-source (noiseStd, fraction in local-color term, common corr)')
for i in range(32):
    print(i, np.round([np.sqrt(vnoise[i]/v0[i]),vd[i]/v0[i],corr.mean(1)[i]],2))
