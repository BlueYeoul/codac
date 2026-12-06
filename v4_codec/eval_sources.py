"""Validation for sender rate controls."""


def packet_rate_options(model, target_hz, *, max_hz=None):
    options = {}
    if max_hz is not None:
        if (
            target_hz is not None
            or not getattr(model, "receiver_span_routing", False)
            or not 12.5 <= max_hz <= 50
        ):
            raise ValueError(
                "max_hz requires receiver span routing, a ceiling in [12.5, 50], and no exact target"
            )
        options["max_hz"] = max_hz
    if target_hz is not None:
        if not hasattr(model, "span_score") or not 12.5 <= target_hz <= 50:
            raise ValueError("target_hz requires a learned segment scorer and must lie in [12.5, 50]")
        options["target_hz"] = target_hz
    return options
