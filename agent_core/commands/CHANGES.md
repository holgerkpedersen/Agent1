
## 2026-11-28 01:03 — feat

**Change**: Modified `model_cmd.py`
**Reason**: The opencode-zen `*-free` models are gated to the OpenCode app and cannot be used outside it, so they are gone from the default `model` listing and picker (`_catalog_entries(..., show_zen=False)`, threaded through `_handle_bare`, `_prompt_model_choice` and `_list_models`). A new `model zen` subcommand is the explicit opt-in and lists only (no prompt, so non-TTY input cannot block). The block stays visible when the ACTIVE model is a zen id, so a pinned row is never invisible. Help text documents the new subcommand.

## 2026-07-30 01:05 — fix

**Change**: Modified `implement_cmd.py`
**Reason**: UnboundLocalError: cannot access local variable 'file_needs_generation' where it is not associated with a value
