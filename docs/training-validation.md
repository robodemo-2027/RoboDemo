# Training Validation

The training release covers Full50, C15, C30, C45, C15-wo and the selected
Refreward recipe. Source checks and CPU tests do not require model weights,
a simulator or a labeling service.

## Recorded Real-Data Checks

The November 20 complete-code verification recorded:

| Component | Coverage |
| --- | --- |
| Data preparation | Five manifests; 10,000 / 3,000 / 6,000 / 9,000 / 3,000 robot episodes; original normalization and reference assignments matched |
| Full50 | One real optimizer update, saved weights, strict public-inference loading and two finite action chunks |
| C15 | One update, full-state save, resumed update, strict public-inference loading |
| C15-wo | One update with robot references, full-state save, resumed update, strict public-inference loading |
| C30/C45 | Real-data manifest and asset validation; same corpus trainer as C15 |
| Refreward | Real features for one query and 12 candidates; two updates, state restoration, one resumed update and exact public-scorer reload |

Full50 supports weights-only saves, not full optimizer-state restoration.
C15/C30/C45/C15-wo preserve model, optimizer, scheduler, RNG, data cursor and
TBPTT state for same-world-size resume.

## Source Release Checks

The public training package uses the same numerical implementations with
the `backbone` namespace used by the public evaluator. Historical workstation
launch scripts are replaced by portable entrypoints. Third-party notices and
the original Refreward numerical sources are retained.

CPU coverage includes all five configuration entrypoints, source imports,
data preparation contracts, label reconstruction, reference maps, scorer
forward/backward, TBPTT sampling, causal transitions and checkpoint recovery.
GitHub Actions runs the public policy and training suites separately.

The November 27 local source-release check used macOS, Python 3.12.14 and
PyTorch 2.6.0, with GPUs and encoder downloads disabled:

| Suite | Result |
| --- | --- |
| Public training package, five launchers and train/eval contracts | 50 passed, 1 skipped |
| Full50 training regressions | 21 passed |
| Corpus training regressions | 58 passed |
| Robot-reference training regressions | 58 passed |
| Human-reference evaluation regressions | 113 passed |
| Robot-reference evaluation regressions | 113 passed |
| **Total** | **413 passed, 1 skipped** |

The skipped test compares labels against a historical private archive;
the public annotation reconstruction and scorer-update tests passed.
Linux/Python 3.10 is covered separately by the release CI matrix.

## Training-To-Evaluation Compatibility

The November 27 follow-up added 18 offline checks in
`training/tests/test_evaluation_contract.py`:

- All five resolved model configurations match the evaluator's architecture
  and data contracts, apart from training initialization and the historical
  Full50 run label.
- Shared policy, Dual-TTT, backbone, reference sampling and normalization
  implementations match the evaluation sources.
- All three trainer families load complete synthetic initialization weights
  and reject missing or unexpected parameters.
- Packed training tokens, action targets and conditioning boundaries agree
  between training and evaluation sources.
- Each trainer's optimizer and scheduler perform two CPU updates on a small
  real Dual-TTT module with a synthetic backbone. Trainable parameter coverage
  is exact, both memory paths receive gradients and frozen tensors stay fixed.
- Saved weights load strictly in a separate process using the public
  evaluator's loader. Reference preload and two execution-memory commits
  produce exactly matching outputs.
- Refreward's original training kernel updates a synthetic-feature scorer;
  the public scorer strictly reloads its weights and reproduces its scores.

Run just these checks without model downloads:

```bash
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  NO_ALBUMENTATIONS_UPDATE=1 \
  python -m pytest -q training/tests/test_evaluation_contract.py
```

No training blocker was found within this source/CPU verification scope.
The small policy fixture uses CPU memory scans and an unfused optimizer;
it does not execute CUDA/FlashAttention kernels or allocate the full backbone.

These checks do not repeat full-duration training, measure new benchmark
success rates or claim bitwise recreation of historical checkpoints.
The training Dockerfile is supplied as source, not a separately validated
training image.
