"""Tests for server-level --default-temperature / --default-top-p / --default-top-k overrides."""

from __future__ import annotations

import pytest
from freetoken.server.args import parse_args
from freetoken.server.generation import resolve_sampling


def _parse(*extra: str):
    args, _ = parse_args(["--model", "dummy", "--dtype", "bfloat16", *extra])
    return args


def test_sampling_overrides_parsed_on_serve_cli() -> None:
    args = _parse("--default-temperature", "1.0", "--default-top-p", "1.0")
    assert args.default_temperature == 1.0
    assert args.default_top_p == 1.0

    args2 = _parse("--default-temperature", "0.0", "--default-top-p", "0.95", "--default-top-k", "40")
    assert args2.default_temperature == 0.0
    assert args2.default_top_p == 0.95
    assert args2.default_top_k == 40

    args3 = _parse("--default-top-k", "-1")
    assert args3.default_top_k == -1


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--default-temperature", "-0.1"),
        ("--default-temperature", "nan"),
        ("--default-temperature", "inf"),
        ("--default-temperature", "-inf"),
        ("--default-temperature", "not-a-number"),
        ("--default-top-p", "0"),
        ("--default-top-p", "-0.5"),
        ("--default-top-p", "1.01"),
        ("--default-top-p", "nan"),
        ("--default-top-p", "inf"),
        ("--default-top-k", "0"),
        ("--default-top-k", "-2"),
        ("--default-top-k", "abc"),
    ],
)
def test_sampling_overrides_reject_invalid_values(flag: str, value: str) -> None:
    with pytest.raises(SystemExit):
        _parse(flag, value)


def test_resolve_sampling_inherits_and_allows_explicit_override() -> None:
    model_sampling = {"temperature": 0.6, "top_p": 0.90, "top_k": 40}
    inherited = resolve_sampling(
        temperature=None,
        top_k=None,
        top_p=None,
        max_tokens=None,
        ignore_eos=False,
        model_sampling=model_sampling,
        default_max_tokens=131072,
    )
    assert inherited.temperature == 0.6
    assert inherited.top_p == 0.90
    assert inherited.top_k == 40
    assert inherited.max_tokens == 131072

    overridden = resolve_sampling(
        temperature=0.0,
        top_k=-1,
        top_p=0.5,
        max_tokens=2048,
        ignore_eos=False,
        model_sampling=model_sampling,
        default_max_tokens=131072,
    )
    assert overridden.temperature == 0.0
    assert overridden.top_k == -1
    assert overridden.top_p == 0.5
    assert overridden.max_tokens == 2048
