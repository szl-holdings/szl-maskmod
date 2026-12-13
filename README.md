# szl-maskmod

Canonical GitHub source for `SZLHOLDINGS/szl-maskmod`.
GitHub bytes are the artifact. Hugging Face Hub is a publish mirror.

<!-- szl:header v1 -->
<!-- Native identity: szl-brand@4309f6fce89179331b0b3ed8c99494e76c5be256; Orbit v2 icon. -->
<p>
  <a href="https://github.com/szl-holdings">
    <img src="https://raw.githubusercontent.com/szl-holdings/szl-brand/4309f6fce89179331b0b3ed8c99494e76c5be256/kit/logos/orbit-v2/suite/szl-icon-32.svg" alt="SZL Holdings — Orbit v2" width="32" height="32" />
  </a>
</p>

**Control before action. Evidence after.**

[Product](https://a-11-oy.com) · [Proof](https://a11oy.net) · [GitHub organization](https://github.com/szl-holdings)
<!-- /szl:header -->

<!-- SZL-KERNEL-STATUS:import-LIVE:START -->
## Scope and data boundary

The clinical scope and data boundary are UNKNOWN. The excerpt does not state that the repository is non-clinical, define a patient-data or PHI policy, or establish a synthetic-only requirement.

## Status

> **STATUS: import-LIVE** on CPU (source-tree / Kernel Hub `get_kernel`). Triton fused path is **UNAVAILABLE**.

| Thing | Label | Method / N / date / what-NOT |
|---|---|---|
| CPU import / `selfcheck` | **import-LIVE** | Local source-tree import + `selfcheck` ok on 2026-11-04 (HQ; torch 2.14.1; CUDA false). `chain_ok=true`, `max_abs_vs_sdpa_causal=2.38e-07`. What-NOT: no tokens/s; no joules; not a Hub immutable-pin qualification. |
| Triton fused kernel | **UNAVAILABLE** | Not claimed LIVE. No cubin and no timed GPU run. |

<!-- SZL-KERNEL-STATUS:import-LIVE:END -->

## Kernel Hub publication

`.github/workflows/hf-kernel-publish.yml` is the only writer of
[`kernels/SZLHOLDINGS/szl-maskmod`](https://huggingface.co/kernels/SZLHOLDINGS/szl-maskmod).
On a published release, or a dispatch from `main`, it builds `build/torch-cpu` and
`build/torch-universal` from `torch-ext/szl_maskmod` at the source commit, pushes them to the
kernel repo's `main` and `v1` branches (fast-forward only), and then checks in a fresh job that
`get_kernel(..., version=1)` serves exactly those bytes. Only after that does it turn the model
repo `SZLHOLDINGS/szl-maskmod` into a pointer card. A weekly job re-verifies what the Hub serves.
`SZL_KERNEL_SOURCE.json` on the kernel repo names the GitHub commit of each build.

Stable API channel:

```python
from kernels import get_kernel

km = get_kernel("SZLHOLDINGS/szl-maskmod", version=1, trust_remote_code=True)
```

For a reviewed production pin, set `SZL_MASKMOD_HF_REVISION` to an immutable **Kernel Hub**
commit (for example the `v1` head named in a verified `hf-kernel-publish` run).
Set `SZL_MASKMOD_HF_REVISION` to the immutable **first-class Kernel Hub** commit
from a verified publication of [`kernels/SZLHOLDINGS/szl-maskmod`](https://huggingface.co/kernels/SZLHOLDINGS/szl-maskmod). Use the `kernels`
client version qualified with that publication. The GitHub source commit,
model-repo commit, and Kernel Hub commit are separate identities.
An observed head, a branch name, or a successful import does not qualify a release.

`trust_remote_code=True` permits execution of the selected repository's Python.
Review that exact revision, its provenance and publication evidence before enabling it.
The format check below only rejects missing or mutable revision inputs; it does not
verify hashes, publisher authorization or compatibility. If that evidence is unavailable,
stop the Hub load and use separately reviewed local source for development.

```python
import os
import re

hf_revision = os.environ.get("SZL_MASKMOD_HF_REVISION", "")
if re.fullmatch(r"[0-9a-f]{40}", hf_revision) is None:
    raise ValueError("A verified immutable Kernel Hub revision is required")

from kernels import get_kernel

km = get_kernel("SZLHOLDINGS/szl-maskmod", revision=hf_revision, trust_remote_code=True)
```

## Source-only development

Review [`torch-ext/szl_maskmod/`](https://github.com/szl-holdings/szl-maskmod/tree/5ad7c3842b15f77486e3a9bfef62c7824543cac8/torch-ext/szl_maskmod)
at that immutable GitHub source revision, separately from any Hub release.
With the source's dependencies already available, run from the reviewed checkout root:

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path("torch-ext").resolve()))
import szl_maskmod as local_kernel
```

This selects local Python source rather than calling the Hub loader. Importing local
source also executes Python. This documentation check does not run that import,
install dependencies, qualify a runtime or establish a Hub publication.

Local API example:

```python
from szl_maskmod import maskmod_attn, ReceiptChain, selfcheck
import torch
q = k = v = torch.randn(1, 2, 8, 16)
y = maskmod_attn(q, k, v, causal=True)
print(selfcheck())
```

Not a FlexAttention rehost. No CUDA benches. No speedup claim.
Doctrine v11. Λ = Conjecture 1 OPEN.

Estate on Hugging Face: models, datasets and Spaces are published under the [SZLHOLDINGS](https://huggingface.co/SZLHOLDINGS) org.

## What this is NOT

- The Triton fused path is UNAVAILABLE; no cubin and no timed GPU run are claimed.
- CPU import-LIVE status provides no tokens/s or joules measurement and is not a Hub immutable-pin qualification.
- An observed head, a branch name, or a successful import does not qualify a release.
- The revision format check does not verify hashes, publisher authorization, or compatibility.
- `trust_remote_code=True` permits execution of the selected repository's Python and requires review of the exact revision, its provenance, and publication evidence before enabling it.

## License

Apache-2.0 — see [LICENSE](LICENSE).
