import warnings

# function_utils is deprecated, but it is still part of the package and therefore
# still tested. Only the warning of this intended import is ignored.
with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message="function_utils module is deprecated",
        category=DeprecationWarning,
    )
    from elasticai.creator.function_utils import FunctionDecorator


def test_can_call_with_name_and_fn():
    outer_name = ""

    def callback(name: str, fn):
        nonlocal outer_name
        outer_name = name
        return fn

    decorate = FunctionDecorator(callback)

    def fn():
        return "x"

    fn = decorate("fn_0", fn)
    assert "x" == fn()
    assert outer_name == "fn_0"
