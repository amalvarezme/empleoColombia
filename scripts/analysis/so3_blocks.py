"""Economic blocks of Table tab:inputs as rows of the figures: the state of the labor market by its two histories, and the four other blocks."""
import numpy as np
NAMES = ("Employment history", "Participation history", "Demand and prices", "Economic policy", "Structure, institutions", "Education")
SERIES = (("employment history",), ("participation history",), ("activity_growth", "department_growth", "expected_growth", "relative_inflation", "permits_growth"),
          ("policy_rate", "income_tax_growth", "vat_growth"), ("informality", "relative_minimum_wage"))


def parts(z, t):
    """Parts of origin t by block [city, block, margin] and whether their four signs are equal: both methods in both members."""
    names = [str(s) for s in z["series"]]; own = np.array([next((i for i, v in enumerate(SERIES) if s in v), 5) for s in names])
    add = lambda x: np.stack([x[:, :, own == i].sum(2) for i in range(6)], 2)
    phi, psi = add(z[f"{t} phi"]), add(z[f"{t} psi"])
    return phi[0], np.abs(np.sign(np.concatenate([phi[1:], psi])).sum(0)) == 4
