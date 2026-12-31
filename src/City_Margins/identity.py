"""One identity between unemployment, employment and participation. Rates are percentages; arrays or tensors."""

__provenance__ = {
    "revision": "research-concept-reasons-and-shocks-behind-unemployment-forecasts-for-23-colo-r09.md",
    "sections": ["One identity", "Forecaster"],
    "equations": ["1", "3"],
    "invariants": ["identity_round_trip", "forecast_employment_meets_identity"],
}


def unemployment(e, p):
    """Eq. (1), first form."""
    return 100 * (1 - e / p)


def employment(u, p):
    """Eq. (1), second form, and Eq. (3) when u and p are forecasts."""
    return p * (1 - u / 100)
