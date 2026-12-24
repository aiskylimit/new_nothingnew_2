"""more arms on the same questions, seeds and optimiser as q11"""
import torch
import torch.nn.functional as F
import q6
import q11

KEEP_P = 0.5
q11.ARMS = {
    'gate': ((4,), 'gate', 'kept', 128, [('full', 2), ('full', 4)]),
    'gjoint': ((2, 4), 'gate', 'kept', 128, [('full', 2), ('full', 4)]),
    'biggate': ((4,), 'gate', 'all', 512, [('full', 2), ('full', 4)]),
    'bigjoint': ((2, 4), 'full', 'all', 512, [('full', 2), ('full', 4)]),
}


class Gated(q11.Low):
    def forward(self, x):
        if self.st.on != 'gate':
            return super().forward(x)
        w = 2.0 * F.linear(F.linear(x.float(), self.A), self.B)
        y = self.base(x)
        return y + (self.st.g[self.st.u - 1][:, None, None] * w).to(y.dtype)


q6.LoRA = Gated
_run, _train = q6.Net.run, q11.train


def run(self, ids, ok, pos, loops=None):
    """one draw per training row and pass, the same for all modules and tokens; mean 1"""
    if self.st.on == 'gate':
        self.st.g = ((torch.rand(loops or self.D, len(ids), generator=self.rng) < KEEP_P).float() / KEEP_P).to(self.dev)
    return _run(self, ids, ok, pos, loops)


def train(net, tr, depths, mode, seed, steps, bs, log):
    net.rng = torch.Generator().manual_seed(1000 + seed)
    return _train(net, tr, depths, mode, seed, steps, bs, log)


q6.Net.run, q11.train = run, train

if __name__ == '__main__':
    q11.main()
