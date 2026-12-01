# Evaluate all candidates on the 20 prototypes
candidates = {
    'A (sum, sum_b)': (new_w_A, new_b_A),
    'B (avg, avg_b+log2)': (new_w_B, new_b_B),
    'C (sum, -0.5||sum||^2+log(1/10))': (new_w_A, new_b_C),
    'D (avg, -0.5||avg||^2+log(1/10))': (new_w_B, new_b_D),
}
# Also E from LP if available
if 'new_b_E' in dir():
    candidates['E (LP)'] = (new_w_E, new_b_E)

for name, (Wc, Bc) in candidates.items():
    logits = Wc @ fc2_w.T + Bc[:, None]
    pred = np.argmax(logits, axis=0)
    acc = np.mean(pred == correct)
    margins = []
    for u in range(20):
        c = correct[u]
        l_correct = logits[c, u]
        l_others = logits[np.arange(10)!=c, u]
        margins.append(l_correct - np.max(l_others))
    print(f"{name}: acc={acc:.4f}, min_margin={min(margins):.4f}, mean_margin={np.mean(margins):.4f}")
