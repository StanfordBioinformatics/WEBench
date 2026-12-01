# WHY: Compare logits and predictions across all candidates on the 8 random inputs.
import numpy as np

pass2 = np.load('/work/pass_2.npz')
pass3 = np.load('/work/pass_3.npz')
pass4 = np.load('/work/pass_4.npz')
pass5 = np.load('/work/pass_5.npz')

src = pass2['source__outputs']
ans1 = pass2['answer__outputs']
flip = pass3['answer_flip__outputs']
gs = pass4['answer_gs__outputs']
shrink = pass5['answer_shrink__outputs']
svd = pass5['answer_svd__outputs']

def analyze(name, logits):
    preds = np.argmax(logits, axis=1)
    mean = np.mean(logits, axis=0)
    print(f"\n{name}:")
    print(f"  Preds: {preds}")
    print(f"  Mean logits per class:")
    for i in range(12):
        print(f"    {i}: {mean[i]:.4f}")
    unaff_pred = np.sum(np.isin(preds, [3,4,8,9]))
    target_pred = np.sum(np.isin(preds, [0,11]))
    print(f"  Unaffected predictions: {unaff_pred}/8")
    print(f"  Target predictions: {target_pred}/8")

analyze("Source", src)
analyze("Answer1 (shrink alpha=1)", ans1)
analyze("Flip", flip)
analyze("GS", gs)
analyze("Shrink (proj)", shrink)
analyze("SVD", svd)
