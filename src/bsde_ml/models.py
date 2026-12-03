import torch
from torch import nn


class DeepBSDENet(nn.Module):
    """Han-Jentzen-E style model: learnable scalar Y_0 and one network Z_t = z(t, X_t).

    The same weights are used at every time step and at every discretization level.
    """

    def __init__(self, d: int, hidden: int = 64, depth: int = 2, y0_init: float = 0.0):
        super().__init__()
        self.d = d
        self.y0 = nn.Parameter(torch.tensor(float(y0_init)))
        layers, width = [], d + 1
        for _ in range(depth):
            layers += [nn.Linear(width, hidden), nn.Tanh()]
            width = hidden
        layers.append(nn.Linear(width, d))
        self.z = nn.Sequential(*layers)

    def z_fn(self, t: float, x: torch.Tensor) -> torch.Tensor:
        tt = torch.full_like(x[:, :1], t)
        return self.z(torch.cat([tt, x], dim=1))

    def milstein_y_terms(self, t, x, sig, dw):
        """Exact closed-form pieces of the Milstein Y correction for the depth-2 tanh MLP (no Jacobian):
        returns (dw . J (sig*dw), sum_i sig_i J_ii) with J = dZ/dx, in a few matmuls."""
        if len(self.z) != 5 or "z_fn" in self.__dict__:  # architecture mismatch, or z_fn replaced on the instance
            return None
        l1, l2, l3 = self.z[0], self.z[2], self.z[4]
        w1 = l1.weight[:, 1:]
        tt = torch.full_like(x[:, :1], t)
        h1 = torch.tanh(l1(torch.cat([tt, x], 1)))
        h2 = torch.tanh(l2(h1))
        s1, s2 = 1 - h1**2, 1 - h2**2
        v = sig * dw
        jv = (((v @ w1.T) * s1) @ l2.weight.T * s2) @ l3.weight.T
        c = torch.einsum("ni,ia,bi->nab", sig, l3.weight, w1)
        tr = torch.einsum("na,nb,ab,nab->n", s2, s1, l2.weight, c)
        return (dw * jv).sum(1), tr


class GradZNet(DeepBSDENet):
    """Z_t = grad_x phi(t, x) for a scalar network phi, so dZ/dx is symmetric (a Hessian).
    This is the regime where the Milstein Y-correction is exact for additive noise (e.g. HJB).
    Costs a Hessian per step, i.e. it gives up the 'second-order-free' property."""

    def __init__(self, d, hidden=64, depth=2, y0_init=0.0):
        super().__init__(d, hidden, depth, y0_init)
        layers, width = [], d + 1
        for _ in range(depth):
            layers += [nn.Linear(width, hidden), nn.Tanh()]
            width = hidden
        layers.append(nn.Linear(width, 1))
        self.phi = nn.Sequential(*layers)

    def z_fn(self, t, x):
        def phi(xi):
            return self.phi(torch.cat([xi.new_tensor([t]), xi])).squeeze()

        return torch.func.vmap(torch.func.grad(phi))(x)

    milstein_y_terms = None  # use the Jacobian fallback
