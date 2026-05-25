#!/usr/bin/env python3
"""
Apply the `reasoning_content` → `reasoning` mirror to LiteLLM's hosted_vllm
chat transformation so prior `<think>` blocks survive multi-turn agent
loops against vLLM ≥ 0.20.

Why this is needed:
  - vLLM 0.20+ reads only `message.reasoning` on incoming chat messages
    (per RFC #27755). The legacy `reasoning_content` field is silently
    dropped before the Qwen3 chat template runs.
  - LiteLLM still stores reasoning under the legacy name and forwards it
    verbatim, so without this patch every prior `<think>...</think>` tag
    is preserved as an empty pair on the wire — the model can't see what
    it reasoned about in earlier turns.
  - This patches LiteLLM's hosted_vllm._transform_messages to mirror
    `reasoning_content` → `reasoning` on every outgoing assistant message.
    Both fields are now sent, so legacy backends still work too.

Properties:
  - Idempotent (greps for the marker before applying).
  - Verified: compiles the patched file with py_compile before exiting.
  - Locates the file via Python imports — works regardless of where pip
    installed litellm.
"""
from __future__ import annotations

import py_compile
import sys
from pathlib import Path

try:
    import litellm.llms.hosted_vllm.chat.transformation as _tx
except Exception as e:
    sys.exit(f"[apply_litellm_patch] ERROR: cannot import litellm hosted_vllm transformation: {e!r}")

FILE = Path(_tx.__file__)
src = FILE.read_text()

# Idempotency marker — the line our patch adds.
MARKER = 'message["reasoning"] = rc'
if MARKER in src:
    print(f"[apply_litellm_patch] already applied — {FILE}")
    sys.exit(0)

# The patch slots in *before* the existing thinking_blocks handling on
# outgoing assistant messages — same indentation level (16 spaces, i.e.
# 4 levels of nesting: class → def → for → if). The TARGET line is
# unique in the file and stable across recent LiteLLM versions.
PATCH = """\
                # vLLM RFC #27755: vLLM renamed the chain-of-thought field to
                # `reasoning` to match OpenAI guidance. LiteLLM stores it as
                # `reasoning_content`. Mirror it back so vLLM's chat template
                # can pick up prior <think> blocks in multi-turn requests with
                # preserve_thinking=true. (precedent: PR #21557 for thinking_blocks)
                rc = message.get("reasoning_content")  # type: ignore
                if rc and not message.get("reasoning"):  # type: ignore
                    message["reasoning"] = rc  # type: ignore

"""
TARGET = '                thinking_blocks = message.pop("thinking_blocks", None)'

if TARGET not in src:
    sys.exit(
        "[apply_litellm_patch] ERROR: insertion site not found in "
        f"{FILE}. LiteLLM's hosted_vllm transformation may have changed; "
        "verify upstream and update this script.\n"
        f"  expected line: {TARGET!r}"
    )

new = src.replace(TARGET, PATCH + TARGET, 1)
FILE.write_text(new)

# Verify the patched file still parses as Python — surfaces an indent /
# syntax error here at build time rather than at first agent turn.
try:
    py_compile.compile(str(FILE), doraise=True)
except py_compile.PyCompileError as e:
    sys.exit(f"[apply_litellm_patch] ERROR: patched file failed py_compile: {e}")

# Quick post-condition: we expect exactly one mirror line.
n = new.count(MARKER)
if n != 1:
    sys.exit(f"[apply_litellm_patch] ERROR: expected exactly 1 patch line, found {n}")

print(f"[apply_litellm_patch] OK: 1 line added; py_compile passed. {FILE}")
