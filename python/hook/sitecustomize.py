"""Install the optional GhostServe patch in SGLang worker processes."""

import os


if os.getenv("SGLANG_GATHER_KV_TO_GPU0", "0") == "1":
    try:
        from ghostserve_patch import install

        install()
    except Exception as exc:
        # A patch installation failure must not prevent SGLang from starting.
        print(f"[ghostserve-rdp] inactive: patch installation failed: {exc}", flush=True)
