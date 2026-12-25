# Equal-data and attention rule (written before the run)

Reason: in the reported run the RF/LR references were refit on training + validation participants
(14 per fold) after the cutoff was chosen, while every neural model was trained on the training
participants only (11 per fold). The comparison between neural and reference models was therefore not on equal data.

Fixed before running:
1. Equal-data comparison A (primary, 14 participants each): every neural model is retrained from the
   same seed on training + validation participants for the number of epochs at which its early
   stopping found the best validation loss; the cutoff stays the one chosen on validation. References unchanged.
2. Equal-data comparison B (11 participants each): references are fit on training participants only.
   Neural models unchanged.
3. The comparisons of the neural models with the reference models and with each other are judged on A with the same paired participant-cluster bootstrap (2,000 resamples);
   B is reported beside it. Both are reported whatever the outcome. No other setting changes.
4. The attention test is repeated on the reported (11-participant) fold models of all ten seeds and of all three
   neural models: per participant, the attention-minus-random difference is averaged over seeds,
   then tested (one-sided Wilcoxon, exact sign-flip). k = 2 is primary; k = 1 and k = 3 are sensitivity.

## Addendum (written before the run): attention test on the proposed model

Reason: item 4 tested the standard-trained gated model. The model proposed in the paper is the gated
model with quality-conditioned degradation training (caft_qa in BENCHMARK_RULE.md).

Fixed before running:
- The same test as item 4, unchanged: masking of the k most-attended rounds against random masking of
  k rounds (same number of random draws), clean test windows, per participant the attention-minus-random
  difference averaged over seeds 42-51, one-sided Wilcoxon and exact sign-flip test.
- Primary: k = 2 with the final round excluded. k = 1 and k = 3, and the all-rounds variant, are sensitivity.
- The fold models are retrained with the degradation-training loop from the same seeds; a retrained model is
  used only if its clean-window predictions equal the stored degradation-benchmark predictions of that model (tolerance 1e-6).
- The result is reported whatever it is. It is the primary attention result; the standard-training result is reported as a comparison.
