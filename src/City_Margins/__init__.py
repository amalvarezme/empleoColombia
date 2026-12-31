"""Reference implementation of the City-Margins formulation (proposal r09).

One module for each mathematical object: identity, forecaster, margins, reasons and scores."""

__all__ = ["forecaster", "identity", "margins", "reasons", "scores"]

__implementation__ = {
    "revision": "research-concept-reasons-and-shocks-behind-unemployment-forecasts-for-23-colo-r09.md",
    "premises": {
        "prediction": "change of the unemployment and participation rates of a city, 1 to 4 quarters ahead",
        "statisticalUnit": "year of the differences averaged over cities",
        "metric": "meanAbsoluteErrorPoints",
        "direction": "lower",
    },
}

__levels__: list = []
__steps__: dict = {}
__records__: dict = {}
