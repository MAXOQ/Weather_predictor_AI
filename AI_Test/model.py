"""
The neural network.

Shape of the problem: each example is a sequence of 14 days, and each day is
described by 83 numbers (8 variables at each of 10 stations, plus 3 whole-region
features). We must map that sequence to 2 numbers -- Atlanta's high and low
temperature anomaly 3 days after the last input day.

Architecture: a frozen linear model, plus a GRU that learns to correct it.

This shape was chosen because of a measured result, not a hunch. A ridge
regression on these same inputs, with its penalty tuned on the validation
split, beat *every* plain GRU configuration tried, and also beat a GRU with a
jointly-trained linear shortcut (see artifacts/sweep_arch.json and
sweep_skip.json). Most of the usable signal in a field of surface observations
really is linear -- "it is cold upstream, so it will be cold here" -- and asking
a recurrent network to rediscover "average these 147 weakly-informative numbers"
from 19,000 examples wastes its capacity. Training the two paths together did
not fix it either: the recurrent part overfits, and dragged the linear part with
it.

So the linear part is solved exactly, in closed form, and then frozen. The
`skip` layer below is loaded with the ridge solution and excluded from the
optimizer, and the GRU head starts at zero output. At initialization the whole
model therefore *is* the ridge regression, and because training keeps the
checkpoint with the best validation score, the recurrent part can only add
skill, never subtract it. The GRU's job is reduced to the genuinely nonlinear
residual: what the best linear combination of the inputs gets wrong.

Why a GRU (a recurrent network) rather than a plain MLP on all 14x83 numbers?
Weather is a *sequence*: what matters is the trend and the order of events -- a
front arriving, pressure falling, an airmass advancing from Birmingham toward
Atlanta. A recurrent layer processes days in order and carries a running state,
so it can represent "things have been warming for three days" directly, and it
shares the same weights across every day, which means far fewer parameters to
fit than a flat MLP would need on ~7,600 training examples.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class WeatherGRU(nn.Module):
    """Sequence-to-value regressor for (TMAX, TMIN) anomaly at +HORIZON days."""

    def __init__(self, n_features: int, hidden: int = 64, layers: int = 1,
                 dropout: float = 0.3, head_hidden: int = 64, n_targets: int = 2,
                 lookback: int = 7, skip: bool = True):
        super().__init__()
        self.n_features = n_features
        self.lookback = lookback
        self.use_skip = skip

        # Normalizing each input feature again inside the model makes training
        # stable even if the incoming scaling is slightly off (which is exactly
        # the situation at prediction time, when the most recent days come from
        # a different source than the training data did).
        self.in_norm = nn.LayerNorm(n_features)

        self.gru = nn.GRU(
            input_size=n_features,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )

        # The head reads two summaries of the sequence: the GRU's final hidden
        # state (which emphasises the most recent days) and the average over all
        # days (which captures the slower background state).
        self.head = nn.Sequential(
            nn.LayerNorm(2 * hidden),
            nn.Linear(2 * hidden, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, n_targets),
        )

        # The linear path: every input day and variable straight to the output,
        # exactly the capacity a ridge regression has. train.py fills it with
        # the closed-form ridge solution and freezes it.
        self.skip = (nn.Linear(lookback * n_features, n_targets)
                     if skip else None)
        self.skip_frozen = False

        # Start both paths at zero so the initial prediction is "no anomaly",
        # i.e. the seasonal normal -- a sensible, unbiased starting point.
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
        if self.skip is not None:
            nn.init.zeros_(self.skip.weight); nn.init.zeros_(self.skip.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, lookback, n_features) -> (batch, n_targets) in degrees F."""
        z = self.in_norm(x)
        seq, h_n = self.gru(z)
        last = h_n[-1]              # (batch, hidden) final layer's last state
        pooled = seq.mean(dim=1)    # (batch, hidden) average over the days
        out = self.head(torch.cat([last, pooled], dim=-1))
        if self.skip is not None:
            # Deliberately the RAW input, not the LayerNorm'd `z`: the ridge
            # weights were fitted on the standardized features that arrive
            # here, so normalizing again would invalidate them.
            out = out + self.skip(x.flatten(1))
        return out

    @torch.no_grad()
    def load_linear(self, W: torch.Tensor, b: torch.Tensor, freeze: bool = True):
        """Install a closed-form linear solution into the skip path.

        W is (n_inputs, n_targets) and b is (n_targets,), matching the layout
        `fit_ridge` returns. Freezing is the default: the point of this path is
        to be a fixed, known-good floor that gradient descent cannot erode.
        """
        if self.skip is None:
            raise ValueError("this model was built with skip=False")
        self.skip.weight.copy_(W.T.to(self.skip.weight.dtype))
        self.skip.bias.copy_(b.to(self.skip.bias.dtype))
        self.skip_frozen = freeze
        for prm in self.skip.parameters():
            prm.requires_grad_(not freeze)

    def param_groups(self, weight_decay: float, skip_weight_decay: float):
        """Optimizer groups. A frozen skip path is left out of the optimizer."""
        skip_params = set()
        if self.skip is not None:
            skip_params = {id(p) for p in self.skip.parameters()}
        rest = [p for p in self.parameters()
                if id(p) not in skip_params and p.requires_grad]
        groups = [{"params": rest, "weight_decay": weight_decay}]
        if self.skip is not None and not self.skip_frozen:
            groups.append({"params": list(self.skip.parameters()),
                           "weight_decay": skip_weight_decay})
        return groups


def count_parameters(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
