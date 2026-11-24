# Specify Extended Half-Life Regression (HLR) parameterization and objective

Type: grilling
Status: open
Blocked by: 01, 02

## Question

Waiting on [Audit DAS3H, Extended HLR, HistGradientBoosting API, and slam200 temporal & cold-start distributions](01-model-and-data-audit.md) and [Lock temporal feature schema and GroupKFold + DEV evaluation protocol](02-temporal-feature-and-eval-protocol.md).

Settle the exact mathematical parameterization, loss function, and numerical bounds for Extended Half-Life Regression ($p = p_0(x_{\text{static}}) \cdot 2^{-\Delta t / h(x_{\text{memory}})}$) before building [Run controlled bake-off prototype (DAS3H-LR vs Extended HLR vs HistGradientBoosting)](04-supervised-bakeoff-prototype.md):

- Feature split between the static baseline probability $p_0 = \sigma(w_0 \cdot x_{\text{static}})$ and the `Memory Half-Life` $h = 2^{w_h \cdot x_{\text{memory}}}$,
- Half-life clipping bounds $[h_{\min}, h_{\max}]$ and clean handling of `is_unseen = 1` / $\Delta t = 0$,
- Loss objective (pure log-loss + L2 regularization vs. Settles & Meeder dual loss with $\alpha$ half-life term) and optimizer settings.
