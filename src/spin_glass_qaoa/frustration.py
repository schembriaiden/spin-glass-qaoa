"""Plaquette frustration in an open rectangular lattice."""

from dataclasses import dataclass

from .ising import IsingModel

type Plaquette = tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class PlaquetteFrustration:
    """Complete elementary plaquettes, and those with negative sign product."""

    plaquettes: tuple[Plaquette, ...]
    frustrated: tuple[Plaquette, ...]

    @property
    def fraction(self) -> float | None:
        """Fraction with negative sign product, undefined without complete faces."""
        return len(self.frustrated) / len(self.plaquettes) if self.plaquettes else None


def plaquette_frustration(model: IsingModel) -> PlaquetteFrustration:
    """Measure frustration on complete elementary faces of the rectangular embedding."""
    if model.shape is None:
        return PlaquetteFrustration((), ())
    rows, columns = model.shape
    signs = {(i, j): 1 if coupling > 0 else -1 for i, j, coupling in model.edges}
    plaquettes, frustrated = [], []
    for r in range(rows - 1):
        for c in range(columns - 1):
            a = r * columns + c
            b, d = a + 1, a + columns
            e = d + 1
            product = signs.get((a, b), 0) * signs.get((b, e), 0)
            product *= signs.get((d, e), 0) * signs.get((a, d), 0)
            if product:
                plaquettes.append((a, b, e, d))
            if product < 0:
                frustrated.append((a, b, e, d))
    return PlaquetteFrustration(tuple(plaquettes), tuple(frustrated))
