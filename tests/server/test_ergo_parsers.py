"""Unit tests for Ergo reasoning (<ctrl1>/<ctrl2>) and tool-call (<ctrl3>/<ctrl4>) parsers."""

from __future__ import annotations

import json

from freetoken.server.api_models import Function, Tool
from freetoken.server.function_call_parser import FunctionCallParser, toolcall_opener_for
from freetoken.server.reasoning_parser import ReasoningParser


def _tools() -> list[Tool]:
    return [
        Tool(
            type="function",
            function=Function(
                name="get_weather",
                description="Get weather",
                parameters={"type": "object", "properties": {"city": {"type": "string"}}},
            ),
        )
    ]


def test_ergo_reasoning_non_stream_and_empty_thinking() -> None:
    rp = ReasoningParser("ergo", force_reasoning=True)
    r, c = rp.parse_non_stream('Plan step 1.<ctrl2>Hello!<ctrl3>{"name":"get_weather","arguments":{"city":"Tokyo"}}<ctrl4>')
    assert r == "Plan step 1."
    assert c == 'Hello!<ctrl3>{"name":"get_weather","arguments":{"city":"Tokyo"}}<ctrl4>'

    rp_empty = ReasoningParser("ergo", force_reasoning=True)
    r2, c2 = rp_empty.parse_non_stream("<ctrl2>Direct reply.")
    assert r2 == ""
    assert c2 == "Direct reply."

    rp_off = ReasoningParser("ergo", force_reasoning=False)
    r3, c3 = rp_off.parse_non_stream("No thinking turn.")
    assert r3 == ""
    assert c3 == "No thinking turn."


def test_ergo_reasoning_streaming_chunks() -> None:
    rp = ReasoningParser("ergo", force_reasoning=True, stream_reasoning=True)
    out_r, out_c = [], []
    chunks = ["Think ", "more.<ct", "rl2>Final ", "answer.<ct", "rl3>{\"name\":\"get_weather\",", "\"arguments\":{\"city\":\"Paris\"}}<ctrl4>"]
    for ch in chunks:
        dr, dc = rp.parse_stream_chunk(ch)
        out_r.append(dr)
        out_c.append(dc)
    fr, fc = rp.flush()
    out_r.append(fr)
    out_c.append(fc)
    assert "".join(out_r) == "Think more."
    assert "".join(out_c) == 'Final answer.<ctrl3>{"name":"get_weather","arguments":{"city":"Paris"}}<ctrl4>'


def test_ergo_tool_call_parser_non_stream_and_stream() -> None:
    assert toolcall_opener_for("ergo") == "<ctrl3>"
    tools = _tools()
    fp = FunctionCallParser(tools, "ergo")
    text = 'Sure, checking.<ctrl3>{"name":"get_weather","arguments":{"city":"NYC"}}<ctrl4>'
    assert fp.has_tool_call(text)
    res = fp.parse_non_stream(text)
    assert res.normal_text == "Sure, checking."
    assert len(res.calls) == 1
    assert res.calls[0].name == "get_weather"
    assert json.loads(res.calls[0].parameters) == {"city": "NYC"}

    # Streaming: partial tag split across chunks
    fp_s = FunctionCallParser(tools, "ergo")
    normals, emitted = [], []
    for ch in ['Sure.<ct', 'rl3>{"name":', '"get_weather",', '"arguments":{"city":', '"Boston"}}', '<ctrl4>']:
        step = fp_s.parse_streaming_increment(ch)
        normals.append(step.normal_text)
        emitted.extend(step.calls)
    assert "".join(normals) == "Sure."
    assert any(c.name == "get_weather" for c in emitted)
    args_joined = "".join(c.parameters for c in emitted)
    assert json.loads(args_joined) == {"city": "Boston"}
