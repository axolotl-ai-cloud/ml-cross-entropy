"""The patched GraniteDocling forward takes the stock arguments and hands fine_route to the model."""

import inspect
from unittest import mock

import pytest
import torch

modeling = pytest.importorskip("transformers.models.granite_docling.modeling_granite_docling")

from _accelerator import DEVICE, GPU_AVAILABLE

from cut_cross_entropy.transformers.granite_docling import cce_forward_multimodal  # noqa: E402
from cut_cross_entropy.transformers.patch import cce_patch  # noqa: E402

STOCK_FORWARD = modeling.GraniteDoclingForConditionalGeneration.forward

needs_fine_route = pytest.mark.skipif(
    "fine_route" not in inspect.signature(STOCK_FORWARD).parameters,
    reason="transformers before 5.27 names the argument tile_fine_mask",
)
skip_no_cuda = pytest.mark.skipif(not GPU_AVAILABLE, reason="Test requires a GPU")

IMAGE_TOKEN_ID = 5
FINE_ROUTES = [False, True, "auto"]


def _params(fn):
    return [(p.name, p.kind, p.default) for p in inspect.signature(fn).parameters.values()]


def _tiny_model():
    from transformers import GraniteDoclingConfig

    config = GraniteDoclingConfig(
        text_config=dict(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        ),
        vision_config=dict(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            image_size=64,
            patch_size=8,
            out_hidden_size=32,
            deepstack_visual_indexes=[0],
        ),
        image_token_id=IMAGE_TOKEN_ID,
        pad_token_id=0,
        density_router_hidden_size=16,
    )
    torch.manual_seed(0)
    return modeling.GraniteDoclingForConditionalGeneration(config)


def _inputs(model, fine_route, device):
    # One page per sample, two tiles; `"auto"` takes the coarse prompt and expands it itself.
    batch_size, tiles = 2, 2
    tokens_per_tile = model.model.image_seq_len * (4 if fine_route is True else 1)
    text = torch.randint(10, 128, (batch_size, 8))
    image = torch.full((batch_size, tiles * tokens_per_tile), IMAGE_TOKEN_ID)
    input_ids = torch.cat([text[:, :2], image, text[:, 2:]], dim=1)
    pixel_values = torch.randn(batch_size, tiles, 3, 64, 64)
    pixel_attention_mask = torch.ones(batch_size, tiles, dtype=torch.bool)
    return dict(
        input_ids=input_ids.to(device),
        attention_mask=torch.ones_like(input_ids).to(device),
        pixel_values=pixel_values.to(device),
        pixel_attention_mask=pixel_attention_mask.to(device),
        fine_route=fine_route,
    )


def _patched_call(model, inputs, **extra):
    cce_patch(model)
    with mock.patch.object(model.model, "forward", wraps=model.model.forward) as spy:
        outputs = model(**inputs, **extra)
    return outputs, spy.call_args.kwargs


@needs_fine_route
def test_forward_signature_matches_stock():
    assert _params(cce_forward_multimodal) == _params(STOCK_FORWARD)


@needs_fine_route
@pytest.mark.parametrize("fine_route", FINE_ROUTES)
def test_fine_route_reaches_model(fine_route):
    model = _tiny_model().eval()
    inputs = _inputs(model, fine_route, "cpu")
    with torch.no_grad():
        expected = model(**inputs).logits
        outputs, model_kwargs = _patched_call(model, inputs)

    assert model_kwargs["fine_route"] == fine_route
    assert "tile_fine_mask" not in model_kwargs
    torch.testing.assert_close(outputs.logits, expected)


@needs_fine_route
@skip_no_cuda
@pytest.mark.parametrize("fine_route", [False, True])
def test_fine_route_loss_matches_stock(fine_route):
    model = _tiny_model().to(DEVICE, torch.bfloat16).train()
    inputs = _inputs(model, fine_route, DEVICE)
    labels = inputs["input_ids"].masked_fill(inputs["input_ids"] == IMAGE_TOKEN_ID, -100)
    expected = model(**inputs, labels=labels).loss
    outputs, model_kwargs = _patched_call(model, inputs, labels=labels)

    assert model_kwargs["fine_route"] is fine_route
    assert outputs.logits is None
    torch.testing.assert_close(outputs.loss, expected, rtol=2e-2, atol=2e-2)
