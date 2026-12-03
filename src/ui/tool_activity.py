"""Render tool activity without exposing inputs or results."""

import streamlit as st


def render_tool_activity(steps: list[dict]) -> None:
    if not steps:
        return
    with st.expander("Tool activity"):
        for step in steps:
            kind = step.get("type")
            timestamp = step.get("timestamp", "")
            tool = step.get("tool", "Agent")
            elapsed = step.get("duration_ms", 0)
            if kind == "tool_start":
                st.text(f"{timestamp} · {tool} started")
            elif kind == "tool_end":
                st.text(f"{timestamp} · {tool} finished in {elapsed} ms")
            elif kind in {"tool_error", "error"}:
                st.text(f"{timestamp} · {tool} failed")
            elif kind in {"guardrails_intercept", "guardrails_verified"}:
                action = step.get("action", "verified")
                st.caption(f"{timestamp} · Guardrails {step.get('stage', '')} {action}")
