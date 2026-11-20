"""
The recurrent decoder network (analysis/rnn_decoder.py trains it; biogui's RnnDecoder runs it live).

Input (B, C, T) feature windows -> 1x1 projection -> optional residual causal conv blocks -> GRU or LSTM ->
dropout -> (vx, vy, clench logit) per window, as analysis/clench_detect.ClenchCNN. The recurrent state is
carried between calls, so live it runs one window at a time at constant cost.
"""

from torch import nn

from analysis.decoder_quickstart import CausalConv1d


class RecurrentDecoder(nn.Module):
    def __init__(self, nCh: int, nHidden: int = 64, nProj: int = 32, convDilations=(), kernel: int = 3,
                 dropout: float = 0.4, cell: str = "gru"):
        super().__init__()
        self.config = dict(nCh=nCh, nHidden=nHidden, nProj=nProj, convDilations=list(convDilations), kernel=kernel,
                           dropout=dropout, cell=cell)
        self.inp = nn.Conv1d(nCh, nProj, 1)
        self.blocks = nn.ModuleList(
            nn.Sequential(CausalConv1d(nProj, nProj, kernel, d), nn.GELU(), nn.Dropout(dropout)) for d in convDilations)
        self.rnn = (nn.GRU if cell == "gru" else nn.LSTM)(nProj, nHidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(nHidden, 3)

    @property
    def convReceptive(self) -> int:
        """Windows the conv blocks look back over (1 without blocks)."""
        return 1 + (self.config["kernel"] - 1) * sum(self.config["convDilations"])

    def forward(self, x, state=None, returnState=False):
        """x (B, C, T) -> (B, 3, T); state carried between calls when given."""
        h = self.inp(x)
        for blk in self.blocks:
            h = h + blk(h)
        y, state = self.rnn(h.transpose(1, 2), state)
        o = self.out(self.drop(y)).transpose(1, 2)
        return (o, state) if returnState else o
