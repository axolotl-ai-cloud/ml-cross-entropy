"""The patched forwards return every output field the stock forward returns."""

import ast
import importlib
import inspect

import pytest

MODELS = {
    "gemma4": "Gemma4CausalLMOutputWithPast",
    "gemma4_unified": "Gemma4UnifiedCausalLMOutputWithPast",
}


def _output_fields(source: str, cls_name: str) -> set[str]:
    fields: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == cls_name
        ):
            fields.update(keyword.arg for keyword in node.keywords if keyword.arg)
    return fields


@pytest.mark.parametrize(("model", "cls_name"), MODELS.items())
def test_patched_forward_keeps_stock_output_fields(model, cls_name):
    stock = pytest.importorskip(f"transformers.models.{model}.modeling_{model}")
    patched = importlib.import_module(f"cut_cross_entropy.transformers.{model}")
    missing = _output_fields(inspect.getsource(stock), cls_name) - _output_fields(
        inspect.getsource(patched), cls_name
    )

    assert not missing, f"{model}: {cls_name} drops {sorted(missing)}"
