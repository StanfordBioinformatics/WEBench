# WHY: analyze logit differences between source and candidates on uniform inputs to judge repair quality
import numpy as np

# Load pass 8 results (source, cand_final, cand7) and pass 9 (source, cand_A)
pass8 = np.load('/work/pass_8.npz', allow_pickle=True)
pass9 = np.load('/work/pass_9.npz', allow_pickle=True)

print("Pass 8 networks:", list(pass8.keys()))
print("Pass 9 networks:", list(pass9.keys()))

# For each network, compute argmax and see if any affected breeds get high logits
source_out = pass8['source__outputs']  # 4x12
cand_final_out = pass8['candidate_final__outputs']
cand7_out = pass8['candidate7__outputs']
cand_A_out = pass9['cand_A__outputs']

breeds = ["Birman","Bombay","British Shorthair","Great Pyrenees","Havanese","Persian","Ragdoll","Russian Blue","Samoyed","Siamese","Sphynx","Wheaten Terrier"]

def analyze(name, outputs):
    print(f"\n{name}:")
    for i in range(4):
        logits = outputs[i]
        top3 = np.argsort(logits)[::-1][:3]
        print(f"  Input {i}: top classes: {top3} ({[breedes[t] for t in top3]}), logits: {[logits[t] for t in top3]}")
    # Average logits per class
    avg = np.mean(outputs, axis=0)
    print(f"  Avg logits: {[f'{breedes[i]}: {avg[i]:.2f}' for i in range(12)]}")

analyze("Source", source_out)
analyze("Candidate final", cand_final_out)
analyze("Candidate 7", cand7_out)
analyze("Candidate A", cand_A_out)

# Also check which candidate preserves unaffected class logits best
# For unaffected classes 1,2,7,10, compare to source
print("\nDifference in unaffected logits (cand - source):")
for name, out in [("final", cand_final_out), ("7", cand7_out), ("A", cand_A_out)]:
    diff = out[:, [1,2,7,10]] - source_out[:, [1,2,7,10]]
    mean_diff = np.mean(np.abs(diff))
    print(f"  {name}: mean abs diff = {mean_diff:.4f}")
