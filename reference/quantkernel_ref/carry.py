from quantkernel_ref.types import OptionInputs

MODEL_KEYS = ("black_scholes", "garman_kohlhagen", "black76")


def carry_yield(model: str, inputs: OptionInputs) -> float:
    if model == "black_scholes":
        return 0.0
    if model == "garman_kohlhagen":
        return inputs.foreign_rate
    if model == "black76":
        return inputs.domestic_rate
    raise ValueError(f"unknown model {model!r}")
