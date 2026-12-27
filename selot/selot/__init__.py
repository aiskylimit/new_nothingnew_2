"""SELOT: selective optimal transport steering (closed-form affine map per layer)."""


def _name_process():
    """nvidia-smi shows "<prefix>::<script>" for our processes instead of "python" (user 2026-12-11: shared GPUs);
    prefix = VLLM_PROCESS_NAME_PREFIX (linh/env.sh), the one vLLM's own engine processes use"""
    import os
    import sys
    prefix = os.environ.get("VLLM_PROCESS_NAME_PREFIX")
    if not prefix:
        return
    try:
        from setproctitle import getproctitle, setproctitle
        if "::" not in getproctitle():                  # vLLM's engine processes keep their own name
            setproctitle(f"{prefix}::{os.path.basename(sys.argv[0] or 'python')}")
    except Exception:
        pass


_name_process()
