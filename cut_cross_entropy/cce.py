# Copyright (C) 2024 Apple Inc. All Rights Reserved.
from dataclasses import dataclass, field
from typing import cast

import torch

from cut_cross_entropy.cce_backward import cce_backward_kernel
from cut_cross_entropy.cce_lse_forward import cce_lse_forward_kernel
from cut_cross_entropy.constants import IGNORE_INDEX
from cut_cross_entropy.doc import CCE_OPTS_DOC, LINEAR_CROSS_ENTROPY_DOC, add_doc_start
from cut_cross_entropy.indexed_dot import indexed_neg_dot_forward_kernel
from cut_cross_entropy.tl_utils import is_triton_greater_or_equal_3_2_0
from cut_cross_entropy.utils import (
    _build_flat_valids,
    _handle_eps,
    handle_reduction_none,
    zero3_gather,
)
from cut_cross_entropy.vocab_parallel.utils import (
    VocabParallelOptions,
    vp_reduce_correct_logit,
    vp_reduce_lse,
)


@dataclass
class CCEParams:
    targets: torch.Tensor
    valids: torch.Tensor | None
    softcap: float | None
    reduction: str
    filter_eps: float | None
    shift: int
    batch_shape: torch.Size
    accum_e_fp32: bool
    accum_c_fp32: bool
    filter_e_grad: bool
    filter_c_grad: bool
    vocab_parallel_options: VocabParallelOptions | None
    zero3_params: list[torch.nn.Parameter] = field(default_factory=list)
    c_grad_chunk_size: int = 0


@torch.compile(fullgraph=True)
def sort_logit_avg(logit_avg: torch.Tensor) -> torch.Tensor:
    return torch.argsort(logit_avg).to(torch.int32)


class LinearCrossEntropyFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        e: torch.Tensor,
        c: torch.Tensor,
        bias: torch.Tensor | None,
        params: CCEParams,
        e2: torch.Tensor | None = None,
        c2: torch.Tensor | None = None,
    ) -> torch.Tensor:
        needs_grad = (
            e.requires_grad
            or c.requires_grad
            or (e2 is not None and e2.requires_grad)
            or (c2 is not None and c2.requires_grad)
        )
        return_logit_avg = needs_grad and params.filter_eps is not None

        ret = cce_lse_forward_kernel(
            e=e,
            c=c,
            bias=bias,
            valids=params.valids,
            softcap=params.softcap,
            return_logit_avg=return_logit_avg,
            e2=e2,
            c2=c2,
        )
        if return_logit_avg:
            assert isinstance(ret, tuple)
            lse, logit_avg = ret
        else:
            assert isinstance(ret, torch.Tensor)
            lse = ret
            logit_avg = None

        if (vp_opts := params.vocab_parallel_options) is not None:
            lse = vp_reduce_lse(lse, pg=vp_opts.group)

            if params.valids is not None:
                targets = params.targets[params.valids + params.shift]
            else:
                targets = params.targets

            vp_valids = (
                ((targets >= vp_opts.start) & (targets < vp_opts.stop)).nonzero().to(torch.int32)
            )
            assert vp_valids.size(1) == 1
            vp_valids = vp_valids.squeeze(-1)

            if params.valids is not None:
                neg_dot_valids = params.valids[vp_valids]
            else:
                neg_dot_valids = vp_valids

            neg_dot_targets = params.targets - vp_opts.start
        else:
            neg_dot_valids = params.valids
            neg_dot_targets = params.targets
            vp_valids = None

        neg_dot = indexed_neg_dot_forward_kernel(
            e=e,
            c=c,
            inds=neg_dot_targets,
            bias=bias,
            shift=params.shift,
            valids=neg_dot_valids,
            softcap=params.softcap,
            out_dtype=lse.dtype,
            e2=e2,
            c2=c2,
        )

        if params.vocab_parallel_options is not None:
            global_neg_dot = neg_dot.new_zeros(lse.size())
            assert vp_valids is not None
            global_neg_dot[vp_valids] = neg_dot

            neg_dot = vp_reduce_correct_logit(
                global_neg_dot, pg=params.vocab_parallel_options.group, dtype=lse.dtype
            )

        nll = neg_dot.add_(lse)

        reduction = params.reduction
        if reduction == "mean":
            loss = nll.mean()
        elif reduction == "sum":
            loss = nll.sum()
        elif reduction == "none":
            loss = handle_reduction_none(params.batch_shape, params.valids, params.shift, nll)
        else:
            raise ValueError(f"Unknown reduction {reduction}")

        ctx.save_for_backward(e, c, bias, lse, params.targets, params.valids, logit_avg, e2, c2)
        ctx.params = params

        return loss

    @staticmethod
    def backward(
        ctx, grad_out: torch.Tensor
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        e, c, bias, lse, targets, valids, logit_avg, e2, c2 = ctx.saved_tensors

        if logit_avg is not None:
            vocab_ordering = sort_logit_avg(logit_avg)
        else:
            vocab_ordering = None

        params = cast(CCEParams, ctx.params)
        reduction = params.reduction
        if reduction == "mean":
            grad_scale = 1 / lse.numel() if lse.numel() else 1.0
        elif reduction == "sum":
            grad_scale = 1.0
        elif reduction == "none":
            grad_scale = 1.0
            grad_out = grad_out.reshape(-1)
        else:
            raise ValueError(f"Unknown reduction {reduction}")

        reduce_e_grad = False
        pg = None
        if (vp_opts := params.vocab_parallel_options) is not None:
            is_my_target = (targets >= vp_opts.start) & (targets < vp_opts.stop)
            targets = torch.where(
                is_my_target,
                targets - vp_opts.start,
                ## NB
                # The backward kernel already uses
                # c.size(0) + 1 as the padding value to ensure that
                # (targets.size(0) % block_size) == 0, so for targets
                # that aren't in this VP rank's range, we can just consider
                # them as padded and all work work as expected.
                targets.new_full((), c.size(0) + 1),
            )

            reduce_e_grad = vp_opts.reduce_e_grad
            pg = vp_opts.group

        # Under DeepSpeed ZeRO-3, saved tensors for c/bias may be stale
        # local shards. Re-gather the full parameters before backward.
        with zero3_gather(params.zero3_params):
            if params.zero3_params:
                # After gathering, read the full weight/bias from the
                # parameter objects since the saved tensor references
                # point to the (now-stale) local shards.
                # `.data` drops requires_grad, which the backward kernel uses to decide
                # whether to compute dc/dbias, so carry it over from the saved tensors.
                c = params.zero3_params[0].data.requires_grad_(c.requires_grad)
                if len(params.zero3_params) > 1:
                    assert bias is not None
                    bias = params.zero3_params[1].data.requires_grad_(bias.requires_grad)

            de, dc, dbias, de2, dc2 = cce_backward_kernel(
                do=grad_out,
                e=e,
                c=c,
                bias=bias,
                lse=lse,
                valids=valids,
                softcap=params.softcap,
                filter_eps=params.filter_eps,
                targets=targets,
                shift=params.shift,
                vocab_ordering=vocab_ordering,
                grad_scale=grad_scale,
                accum_e_fp32=params.accum_e_fp32,
                accum_c_fp32=params.accum_c_fp32,
                filter_e_grad=params.filter_e_grad,
                filter_c_grad=params.filter_c_grad,
                reduce_e_grad=reduce_e_grad,
                pg=pg,
                c_grad_chunk_size=params.c_grad_chunk_size,
                e2=e2,
                c2=c2,
            )

        return de, dc, dbias, None, de2, dc2


def linear_cross_entropy_apply(
    e: torch.Tensor,
    c: torch.Tensor,
    bias: torch.Tensor | None,
    params: CCEParams,
    e2: torch.Tensor | None = None,
    c2: torch.Tensor | None = None,
) -> torch.Tensor:
    loss = LinearCrossEntropyFunction.apply(e, c, bias, params, e2, c2)
    assert isinstance(loss, torch.Tensor)

    if params.shift != 0 and params.reduction == "none":
        loss = loss[..., params.shift :]

    return loss


@add_doc_start(LINEAR_CROSS_ENTROPY_DOC)
@add_doc_start(*(doc_str + "\n" for doc_str in CCE_OPTS_DOC))
def cce_linear_cross_entropy(
    e: torch.Tensor,
    c: torch.Tensor,
    targets: torch.Tensor,
    bias: torch.Tensor | None = None,
    ignore_index: int = IGNORE_INDEX,
    softcap: float | None = None,
    reduction: str = "mean",
    shift: bool | int = 0,
    filter_eps: float | str | None = "auto",
    accum_e_fp32: bool = False,
    accum_c_fp32: bool = False,
    filter_e_grad: bool = True,
    filter_c_grad: bool = True,
    vocab_parallel_options: VocabParallelOptions | None = None,
    zero3_params: list[torch.nn.Parameter] | None = None,
    c_grad_chunk_size: int = 0,
    e2: torch.Tensor | None = None,
    c2: torch.Tensor | None = None,
) -> torch.Tensor:
    if not isinstance(c_grad_chunk_size, int) or c_grad_chunk_size < 0 or c_grad_chunk_size % 128:
        raise ValueError("c_grad_chunk_size must be zero or a positive integer multiple of 128")
    if c_grad_chunk_size and c.requires_grad:
        if not accum_c_fp32 or not is_triton_greater_or_equal_3_2_0():
            raise ValueError(
                "Chunked classifier accumulation requires FP32 accumulation and Triton >= 3.2"
            )
    assert e.size()[0:-1] == targets.size()
    assert e.size(-1) == c.size(1)
    device_module = torch.get_device_module(e.device)
    if not getattr(device_module, "is_bf16_supported", lambda: False)():
        raise RuntimeError(
            "Cut Cross Entropy requires an ampere GPU or newer. "
            "Consider using torch_compile_linear_cross_entropy for scenarios where one is not available."
        )

    batch_shape = targets.size()

    e = e.contiguous()
    c = c.contiguous()
    targets = targets.contiguous()

    shift = int(shift)
    valids = _build_flat_valids(targets, ignore_index, shift)

    e = e.flatten(0, -2)
    targets = targets.flatten()

    if e2 is not None:
        assert c2 is not None
        assert e2.size()[0:-1] == batch_shape
        assert e2.size(-1) == c2.size(1)
        assert c2.size(0) == c.size(0)
        e2 = e2.contiguous().flatten(0, -2)

    if (targets.data_ptr() % 16) != 0:
        targets = torch.nn.functional.pad(targets, (0, 1))[:-1]

    assert (targets.data_ptr() % 16) == 0
    cce_params = CCEParams(
        targets,
        valids,
        softcap,
        reduction,
        _handle_eps(filter_eps, e.dtype),
        shift,
        batch_shape,
        accum_e_fp32,
        accum_c_fp32,
        filter_e_grad=filter_e_grad and filter_eps is not None,
        filter_c_grad=filter_c_grad and filter_eps is not None,
        vocab_parallel_options=vocab_parallel_options,
        zero3_params=zero3_params or [],
        c_grad_chunk_size=c_grad_chunk_size,
    )

    return linear_cross_entropy_apply(e, c, bias, cce_params, e2, c2)
