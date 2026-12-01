# Proposed controlled training pilot

The fixed-weight diagnostics motivate a short-run training comparison. The question is whether the normalization change affects learning beyond its effect on gradient magnitude. This is a proposed protocol, not a completed or approved experiment.

## Initial comparison

Start all conditions from the same pinned XLM-R initialization for a new training run, or from one shared checkpoint for a continued-training study. Choose one interpretation before running the pilot. Keep the regularized layer at L12.

| Condition | SIGReg input | Alignment coefficient | Role |
| --- | --- | ---: | --- |
| MLM control | None | 0 | Reference without SIGReg |
| Original | Unit-normalized CLS | 0.1 | Reference objective |
| Rescaled, magnitude match | Unit-normalized CLS times sqrt(768) | 0.0004 | Approximate gradient-strength control |
| Rescaled, same coefficient | Unit-normalized CLS times sqrt(768) | 0.1 | Isolate the normalization intervention at fixed coefficient |
| Rescaled, intermediate | Unit-normalized CLS times sqrt(768) | 0.001 or 0.01 | Optional coefficient sensitivity |

The same-coefficient comparison changes normalization while holding the nominal coefficient fixed; it does not hold gradient magnitude fixed. Include it in a bounded feasibility test before allocating the full training budget. If it is unstable or exceeds a predefined stopping threshold, report that outcome rather than silently substituting a smaller coefficient. The magnitude-matched condition helps assess whether differences persist when initial gradient strength is approximately matched.

The 0.0004 value is based on fixed-weight measurements at XLM-R and the two SIGReg checkpoints. It is not a guaranteed match at initialization or later steps. Measure the ratio at the selected starting point on a separate training-only calibration sample; either retain 0.0004 as a fixed reference or predefine a rule for calibrating a new coefficient before training. Matching average gradient norms does not match gradient directions or optimizer updates.

## Controls and measurements

- Use matched training examples, batch order, masks, projection seeds, dropout seeds, optimizer, learning rate, clipping, precision and update counts. Record the exact code and model revisions and optimizer initialization.
- Begin with a small feasibility run to measure time, memory, finite losses and gradient norms. Agree on the update budget, evaluation checkpoints, stopping thresholds and independent training seeds before the main pilot. Do not select settings using held-out test performance.
- Log MLM and SIGReg losses separately, weighted pre-clipping gradient norms, clipping frequency, learning rate and validation MLM loss. Raw SIGReg loss is not directly comparable as a quality metric across different input scalings.
- Use a separate held-out validation sample to measure cross-lingual retrieval, effective rank under a consistent definition and alignment across layers. For a downstream check, reuse the team's frozen-classifier protocol with training and development data separated from test data.
- Treat a single-seed run as feasibility evidence only; replicate promising comparisons across independent training seeds before making general claims. Preserve unfavorable and null results.

## Layer placement

After assessing normalization and coefficient sensitivity at L12, compare L9 and L12 at the same chosen objective settings. A full normalization-by-layer factorial would be required to estimate their interaction. If comparing layer-specific magnitude-matched coefficients, define the calibration protocol in advance and report the coefficient differences. The present diagnostics do not establish that earlier-layer regularization improves performance.
