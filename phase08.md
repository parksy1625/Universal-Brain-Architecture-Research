# Phase 08: Synchronization-inspired recurrent network (SRN)
Working hypothesis, not a biological brain model or a claim of novelty.
Prior UBM experiments motivate testing contextual interaction, temporal state and nonlinear transformation separately.
For token embedding x_t, maintain K recurrent slots h_(t-1,k).
r_tk = sigmoid(q(x_t) dot key(h_(t-1,k))/sqrt(d))
u_tk = tanh(Wx x_t + Wh h_(t-1,k) + e_k)
h_tk = (1-r_tk) h_(t-1,k) + r_tk u_tk
y_t = x_t + Wo mean_k(h_tk)
Use a residual nonlinear FFN after mixing. No token-to-token attention.
This is a gated recurrent memory hypothesis, related to existing recurrent and slot-memory models. Slot interaction is implicit through shared input; explicit inter-slot coupling is future work.
First test: synthetic delayed associative recall, matched training examples, seeds, parameter counts reported, held-out examples, and a causal Transformer baseline. Compare full SRN against a constant-gate control. Do not infer language ability from synthetic recall.
Phase 08 smoke test validates gradients, causal prefix invariance and shape only; training comparison belongs to Phase 09/10.
