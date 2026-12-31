"""Employment and participation margins of a change of unemployment."""
import numpy as np

__provenance__ = {
    "revision": "research-concept-reasons-and-shocks-behind-unemployment-forecasts-for-23-colo-r09.md",
    "sections": ["Two margins"],
    "equations": ["4", "5"],
    "invariants": ["margins_add_up", "margins_change_sign_with_order"],
}


def margins(e_a, p_a, e_b, p_b):
    """Eq. (4): the two margins from state a to state b, in points of unemployment. By Eq. (5) they add up to its change."""
    return -50 * (1 / p_a + 1 / p_b) * (e_b - e_a), -50 * (e_a + e_b) * (1 / p_b - 1 / p_a)


def dominant(m_e, m_p):
    """Margin of larger absolute value: 0 for employment, 1 for participation."""
    return (np.abs(m_p) > np.abs(m_e)).astype(int)
