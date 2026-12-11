# DeepSeek-V4.1-Flash Dual-Catalog DP4-EP4 Integrated Snapshot Runbook (4× SM120 PCIe)

End-to-end runbook to clone, build, export, inspect, and serve the complete **11 Dec 2026** integrated **DeepSeek-V4.1-Flash dual-catalog DP4-EP4** stack on 4× NVIDIA SM120 PCIe GPUs (e.g., 4× RTX PRO 6000 Blackwell) directly from three matching `fernandaspets/*` fork branches — with zero manual PR merging or patching.

> **Why this snapshot exists:** The currently open upstream PRs cover only the base contracts and a subset of runtime/kernel changes (`NVIDIA/hyperflare-inference` `#857`, `#891`, `#892`, `#901`, `#902`, `#913`–`#917`, `#936`–`#939`; `local-inference-lab/hyperflare-recipes` `#257`, `#265`, `#266`; `local-inference-lab/flashinfer` `#275`, `#306`, `#307`). Evaluating dual-catalog DP4-EP4 solely from those standalone PRs omits the integrated split-speculative scheduling/stream-chaining work, heterogeneous overlap, prefix-cache and routing fixes, high-concurrency (128/rank) recipe staging updates, and SM120 `b12x` MoE/GEMM/MLA/collective optimizations. Each branch below is a single clean, squashed code snapshot sitting directly on its tested upstream merge-base (un-rebased to stay faithful to the integrated tree). Individual reviewable PRs remain separate upstream.
>
> Performance measurements are intentionally omitted from this runbook while evaluation on the integrated export is still in progress.

## 1. Snapshot Branches and Pinned SHAs (11 Dec 2026)

Every branch uses the same name: **`dp4-ep4-dual-catalog-20261211`**.

| Repository (`fernandaspets/*`) | Branch | Code Commit SHA | Code Tree SHA | Un-rebased Upstream Base | Upstream `main` on 2026-12-11 (commits ahead) |
|---|---|---|---|---|---|
| [`fernandaspets/hyperflare-inference`](https://github.com/fernandaspets/hyperflare-inference/tree/dp4-ep4-dual-catalog-20261211) | `dp4-ep4-dual-catalog-20261211` | `4bc9823c74f38464fc0ebc18f7c344325a226304` | `fa131ff674d464a2ed0014d4a006750d46f5db1a` | `ef4b69c780739b9ffdbd83069d5429ee63d8324f` | `8179da72607a5b8f5d0b13ded5baae749035ce73` (+10) |
| [`fernandaspets/hyperflare-recipes`](https://github.com/fernandaspets/hyperflare-recipes/tree/dp4-ep4-dual-catalog-20261211) | `dp4-ep4-dual-catalog-20261211` | `8dd03c1bfec9a3fca0efb770429be01d325487c9` *(branch `HEAD~1`; `HEAD` adds only this file)* | `04717b53aea21e16344574cb47ff3fb8e0d16e7b` | `736d766dabea54877cd455f96f8af41669177765` | `4777ba3b44fb4885287b3e0cbe9db4fd7cea7bfb` (+6) |
| [`fernandaspets/flashinfer`](https://github.com/fernandaspets/flashinfer/tree/dp4-ep4-dual-catalog-20261211) | `dp4-ep4-dual-catalog-20261211` | `faa5398574a5ac11d6385022586a13019c3feedb` | `a772841dddb0a3d906659f983cec19be7d9ddba6` | `0ac499ae0a026279817e8c25667d22e69c3ed60b` | `acdbfd07e6400d319069e3783a72b7241ec32f0f` (+5) |

### Relationship to Open Upstream PRs

- **`NVIDIA/hyperflare-inference`:** Includes the functionality from `#857` (direct ancestor), `#891`, `#892`, `#901`, `#902`, `#913`–`#917`, `#936`–`#939`, closed `#940` (host-resident NUMA Engram + persistent SIMD gather pool), plus the integrated DP-EP scheduler, prefix router, heterogeneous overlap, causal split-depth controller, unmasked Wide split proposal-to-verify stream chaining, adaptive barriers, closed-schema DSML parameter guard, and warm-load preparation trims (`FORMAT_VERSION = 2`, `ABI_VERSION = 6`, `REQUEST_LANES = 512`). Note: open PR branches `#891`–`#917` and `#936`–`#939` were separately rebased onto upstream `1d870b76a99ed85da6c91486110698c747a51162` (`#906`, `#921`) with review follow-ups; this snapshot stays on the integrated `ef4b69c7` base.
- **`local-inference-lab/hyperflare-recipes`:** `#257` (`594f414e`), `#265` (`6ad2e9db`), and `#266` (`17c9534c`) are all reflected in `8dd03c1b`, plus 128/rank staging and admission updates, tiled draft/row liveness, compact verify target logits, 2D-tiled fused speculative commit masks, preparation example sharing, unbacked split proposal pool, nominal live-token hetero-EP tuning, tiled Markov step, optional inline MXFP8 MMA scale emission in mHC overlap, wide verify/decode CSMLA extend routing + fused MXFP8 `wo` projection, and EP `ep_valid_tokens` forwarding (falling back automatically when `prepared_moe_mxfp8_live_out` is absent in `b12x`).
- **`local-inference-lab/flashinfer`:** Includes the merged `#275`, `#306`, and `#307` capabilities plus PCIe EP All-to-All schedule/wait-kernel updates, SM120 W4A8 compact MoE (`m64` phase 2 + `m128` TMA + branchless CSF + CuTe prequant/routing), SM120 dense/blockscaled MXFP8 GEMM (`128x256x64` DP/Stream-K prefill, DP4 `wo` projection policy, producer-warp TMA sync matching upstream `#351`) and TC-GEMV updates, SM120 MLA/indexer/mHC updates, deferred trailing `pcie_dma` done-flag wait, collective tuning bucket deduplication, and cross-recipe tuning restore. Note: small post-merge CI/review commits live on the standalone GitHub PR heads `#275` (`330e749b`), `#306` (`a49d6ac2`), and `#307` (`4dc4ea3a`).

## 2. Architecture in Brief

A single dual-catalog DP4-EP4 core (`gb202-dp4ep4-<YYYYMMDDHHMM>`, deployment ID `gb202-dp4ep4`) bundles two captured CUDA-graph families over the same EP-sharded routed experts (`96/rank` of `384`), independent per-rank KV pools, shared read-only host Engram mapping (`1×` across the four ranks), and speculative RNG state:

- **Narrow (`narrow-*`):** Tensor-Parallel Attention + EP-local MoE used when simultaneous fleet concurrency is at or below `--dp-ep-narrow-max-fleet-concurrency` (`32` below).
- **Wide (unprefixed):** Data-Parallel Attention + Expert-Parallel MoE (via `b12x.comm.pcie.EpAllToAll`) used above the narrow ceiling up to `4 × --max-concurrency-per-rank` (`4 × 128 = 512` fleet requests below).
- **Split speculation + packed grammar masks:** `--speculative-schedule split --packed-grammar-mask` emits paired `packed-proposal{B}x8-drafts7` and `packed-verify{B}x8-drafts7-tokens{P}` graphs (wide ladder: 64 shapes across 25 unique `M` at capacity `1024`, budget `64`; narrow ladder: 28 shapes across 13 unique `M`).

## 3. Prerequisites

- Linux `x86_64`, 4× NVIDIA SM120 PCIe GPUs with peer-to-peer BAR1 access (95+ GiB VRAM per GPU for full C512 dual-catalog export, e.g., RTX PRO 6000 Blackwell).
- Sufficient host RAM and fast local NVMe storage for the Hugging Face checkpoint cache, read-only host-mapped Engram weights, kernel tuning cache, and exported core directory.
- Python `3.12` (`>=3.12,<3.13`), [`uv`](https://docs.astral.sh/uv/), Rust toolchain `>= 1.88` (for `flare-cli` and `flare_heliopause`), OpenSSL and `liburing` development headers/libraries, and `jq`.
- Local or Hub access to `deepseek-ai/DeepSeek-V4.1-Flash-1017` pinned at revision `1bae0e1088993b9b82de08f59de5be5a34e42170`.

Key Python dependency versions locked in `hyperflare-inference/uv.lock` on `4bc9823c`:
`torch==2.14.1+cu132`, `torchvision==0.29.1+cu132`, `triton==3.8.0`, `transformers[torch,vision,chat_template]==5.23.0`, `nvidia-cutlass-dsl[cu13]==4.8.1`, `nvidia-cublas==13.11.0.59`, `apache-tvm-ffi==0.1.16`, `cuda-python==13.3.1`, `cuda-bindings==13.3.1`.

## 4. Clone the Three Snapshot Branches

```sh
set -euo pipefail
export WORK=/path/to/dp4ep4-work
export BRANCH=dp4-ep4-dual-catalog-20261211
mkdir -p "$WORK/bin"

git clone --branch "$BRANCH" --single-branch https://github.com/fernandaspets/hyperflare-inference.git "$WORK/rt"
git clone --branch "$BRANCH" --single-branch https://github.com/fernandaspets/hyperflare-recipes.git "$WORK/recipes"
git clone --branch "$BRANCH" --single-branch https://github.com/fernandaspets/flashinfer.git "$WORK/fi"

# Verify pinned commits/trees (recipes HEAD~1 is the code commit; HEAD only adds this runbook)
test "$(git -C "$WORK/rt" rev-parse HEAD)" = "4bc9823c74f38464fc0ebc18f7c344325a226304"
test "$(git -C "$WORK/rt" rev-parse 'HEAD^{tree}')" = "fa131ff674d464a2ed0014d4a006750d46f5db1a"
test "$(git -C "$WORK/fi" rev-parse HEAD)" = "faa5398574a5ac11d6385022586a13019c3feedb"
test "$(git -C "$WORK/fi" rev-parse 'HEAD^{tree}')" = "a772841dddb0a3d906659f983cec19be7d9ddba6"
test "$(git -C "$WORK/recipes" rev-parse 'HEAD~1')" = "8dd03c1bfec9a3fca0efb770429be01d325487c9"
test "$(git -C "$WORK/recipes" rev-parse 'HEAD~1^{tree}')" = "04717b53aea21e16344574cb47ff3fb8e0d16e7b"
echo "All three snapshot checkouts verified."
```

*(Optional: append `--depth 2` to each `git clone` if you do not need the upstream history prior to the merge-base.)*

## 5. Build the Python Environment, `flare_heliopause`, and Native `flare`

Use a **fresh** Python `3.12` virtual environment rather than overlaying an older export environment. If OpenSSL and `liburing` headers/libraries live outside `/usr`, export `OPENSSL_DIR`, `OPENSSL_LIB_DIR`, `OPENSSL_INCLUDE_DIR`, `PKG_CONFIG_PATH`, and `LD_LIBRARY_PATH` first.

```sh
set -euo pipefail
export V="$WORK/venv"

# 1. Populate the locked base environment from hyperflare-inference/uv.lock
UV_PROJECT_ENVIRONMENT="$V" uv sync --locked --python 3.12 --project "$WORK/rt" --extra prepare

# 2. Overlay the three snapshot checkouts and rebuild flare_heliopause natively
#    (rebuilding $WORK/rt/heliopause is required because its package version stays 0.1.0;
#    set BUILD_NVEP=0 on FlashInfer if you want to skip the optional NVEP/NIXL-EP native build)
VIRTUAL_ENV="$V" uv pip install --python "$V/bin/python" --no-deps "$WORK/fi"
VIRTUAL_ENV="$V" uv pip install --python "$V/bin/python" --no-deps -e "$WORK/recipes" -e "$WORK/rt"
VIRTUAL_ENV="$V" uv pip install --python "$V/bin/python" --no-deps "$WORK/rt/heliopause"

# 3. Verify module origins and the pre-GPU manifest validator binding
"$V/bin/python" -c '
import b12x, flashinfer, flare_heliopause, hyperflare_recipes, ignition
for m in (b12x, flashinfer, flare_heliopause, hyperflare_recipes, ignition):
    print(f"{m.__name__}: {m.__file__}")
assert hasattr(flare_heliopause, "export_validate_preparation_manifest")
'

# 4. Build the native flare CLI binary
CARGO_TARGET_DIR="$WORK/rt/target" cargo build --locked --release --manifest-path "$WORK/rt/flare-cli/Cargo.toml"
cp "$WORK/rt/target/release/flare" "$WORK/bin/flare"
export F="$WORK/bin/flare"
sha256sum "$F"
```

*(Note: on single-host PCIe deployments, leave `CUDA_VISIBLE_DEVICES` unset so Ignition binds ranks to `--gpus 0-3` directly. Also leave `B12X_DYNAMIC_DETERMINISTIC_OUTPUT`, `B12X_SM120_CONSUMER_PDL`, `B12X_SM120_DSMEM_SPLIT`, and `B12X_TC_GEMV_DSMEM_SPLIT` unset; SM120 PDL and automatic DSMEM cluster sizing already default on in this FlashInfer snapshot, and overriding them alters `b12x` forward-cache keys.)*

## 6. Configure and Export the Dual-Catalog DP4-EP4 Core (C512, 128/rank × 4)

Write `$WORK/flare.toml` with resolved absolute paths (TOML does not expand environment variables, and Ignition rejects unknown keys). Do not set bare `max_concurrency` under `[defaults]` or `[models.*]`.

```sh
set -euo pipefail
mkdir -p "$WORK/hub-cache" "$WORK/kernel-cache" "$WORK/core-cache" "$WORK/staging" "$WORK/prefix"
cat > "$WORK/flare.toml" <<EOF
[paths]
hub_cache = "$WORK/hub-cache"
kernel_cache = "$WORK/kernel-cache"
core_cache = "$WORK/core-cache"
export_staging = "$WORK/staging"
prefix_cache = "$WORK/prefix"
EOF
```

*(If seeding `kernel_cache` from an existing prior cache directory, copy it first with `cp --reflink=auto -a <old-kc> "$WORK/kernel-cache"` rather than mutating the original directory in place. Expect forward recompilation on the first export from this snapshot.)*

Set the pinned checkpoint reference (add `HF_HUB_OFFLINE=1` once the revision is already populated inside `$WORK/hub-cache`):

```sh
set -euo pipefail
export CKPT="deepseek-ai/DeepSeek-V4.1-Flash-1017@1bae0e1088993b9b82de08f59de5be5a34e42170"

# Adjust --compile-workers to match host CPU count and available RAM (default is 8).
"$V/bin/ignition" export \
  "$CKPT" \
  --gpus 0-3 \
  --config "$WORK/flare.toml" \
  --compile-workers 8 \
  --verbose \
  --dp-ep \
  --max-concurrency-per-rank 128 \
  --dp-ep-narrow-max-fleet-concurrency 32 \
  --speculative-schedule split \
  --packed-grammar-mask \
  --mtp-draft-tokens 7 \
  --speculative-token-capacity 1024 \
  --speculative-graph-budget 64 \
  --ep-dispatch-codec mxfp8 \
  --ep-combine-codec mxfp8 \
  --ep-expert-layout interleaved \
  --ep-hetero-recv-tokens 8192 \
  --mla-compute-mode bf16 \
  --packed-prefill \
  --prefill-chunk-size 4096 \
  2>&1 | tee "$WORK/export-c512.log"
```

### Key Flag Notes

- **`--ep-combine-codec mxfp8` vs. `bf16`:** The command above selects `mxfp8` to quantize EP All-to-All combine payloads over PCIe. To use unquantized lossless BF16 combine instead (the recipe default on `8dd03c1b`), replace `--ep-combine-codec mxfp8` with `--ep-combine-codec bf16`.
- **`--mla-compute-mode bf16`:** Explicit pin matching the recipe default (`DeepSeek41Parameters.mla_compute_mode = "bf16"`). Passing `auto` resolves to `fp8` inside `b12x` compressed sparse MLA tuning.
- **Defaults applied automatically (no extra flags needed):** `expert_scale_compression = "csf"` and `image_concurrency = 4`.
- **Reusing weights (`--reuse-weights`):** If you already have an exported DeepSeek-V4.1 core for the same checkpoint revision in a fresh copy of `core_cache`, you may add `--reuse-weights`; drop the flag if validation rejects a changed view shape or slice.
- **Lower concurrency / C256 variant:** Replace `--max-concurrency-per-rank 128` with `64` (fleet concurrency `256`).
- **Fail-closed flag checks:** Under `--dp-ep`, passing bare `--max-concurrency`, setting `--dp-ep-narrow-max-fleet-concurrency` above `--max-concurrency-per-rank`, or passing the removed legacy `--dp-ep-narrow-lanes` flag is rejected on CPU before weight loading.
- **Development signing key:** Omitting `[publishing]` in `$WORK/flare.toml` writes `development-signing-key.pem` and `development-publisher.json` beside `$WORK/flare.toml` and emits the signed core at `$WORK/core-cache/models/DeepSeek-V4.1-Flash-1017/gb202-dp4ep4-<YYYYMMDDHHMM>`.

## 7. Inspect the Exported Core

Replace `<YYYYMMDDHHMM>` with the exported directory timestamp:

```sh
set -euo pipefail
export F="$WORK/bin/flare"
export CORE="$WORK/core-cache/models/DeepSeek-V4.1-Flash-1017/gb202-dp4ep4-<YYYYMMDDHHMM>"

test -d "$CORE" || { echo "Missing exported core directory: $CORE" >&2; exit 1; }
"$F" inspect --graphs --publisher-keys "$WORK/development-publisher.json" "$CORE" | tee "$WORK/dual-inspect.txt"
"$F" inspect --json --graphs --publisher-keys "$WORK/development-publisher.json" "$CORE" > "$WORK/dual-inspect.json"

EXPECTED_PER_RANK=128 "$V/bin/python" - "$WORK/dual-inspect.json" <<'PY'
import json, os, sys

expected_per_rank = int(os.environ["EXPECTED_PER_RANK"])
with open(sys.argv[1], encoding="utf-8") as fh:
    doc = json.load(fh)

par = doc["model"]["parallelism"]
assert par["mode"] == "dp_ep", par
assert par["world_size"] == 4, par
assert par["ep_max_local_tokens"] == 4096, par
assert par["ep_hetero_recv_tokens"] == 8192, par
assert par.get("dp_ep_narrow_max_fleet_concurrency") == 32, par
assert "dp_ep_narrow_lanes" not in par, par

deployments = doc.get("deployments") or []
assert deployments and deployments[0]["id"] == "gb202-dp4ep4", deployments

per_rank = doc["model"]["max_active"]
assert per_rank == expected_per_rank, (per_rank, expected_per_rank)

ranks = doc["ranks"]
assert len(ranks) == 4, len(ranks)
graphs = [g["name"] for g in ranks[0]["execution_graphs"]]
wide_graphs = [g for g in graphs if not g.startswith("narrow-")]
narrow_graphs = [g for g in graphs if g.startswith("narrow-")]
assert wide_graphs and narrow_graphs, (len(wide_graphs), len(narrow_graphs))

assert any(g.startswith("packed-proposal") for g in wide_graphs), "missing wide packed-proposal graphs"
assert any(g.startswith("packed-verify") for g in wide_graphs), "missing wide packed-verify graphs"
assert any(g.startswith("narrow-packed-proposal") for g in narrow_graphs), "missing narrow packed-proposal graphs"
assert any(g.startswith("narrow-packed-verify") for g in narrow_graphs), "missing narrow packed-verify graphs"

split = (doc.get("speculation") or {}).get("split") or {}
assert split.get("schedule") == "split", split
assert split.get("packed_grammar_width") == 8, split

fp = doc["core"]["publisher"]["fingerprint"]
assert len(fp) == 64 and all(c in "0123456789abcdef" for c in fp.lower()), fp
print(
    f"inspect OK: DP4-EP4 fleet={per_rank * 4} ({per_rank}/rank) narrow<=32 "
    f"wide={len(wide_graphs)} narrow={len(narrow_graphs)} fp={fp}"
)
PY
```

## 8. Serve with Native `flare run`

```sh
set -euo pipefail
export DEV_KEY_FINGERPRINT="$(jq -r '.core.publisher.fingerprint' "$WORK/dual-inspect.json")"

"$F" run --host 127.0.0.1 --port 8011 \
  --publisher-keys "$WORK/development-publisher.json" \
  --dangerously-approve-key "$DEV_KEY_FINGERPRINT" \
  --dangerously-accept-publisher local-development \
  "$CORE" 2>&1 | tee "$WORK/flare-dual-run.log"
```

- `flare run` defaults to the core's exported per-rank concurrency (`128/rank` = `512` fleet slots). Pass `--max-concurrency-per-rank <N>` to cap lower; bare `--max-concurrency` is rejected on DP-EP cores.
- Expected ready line:
  `http://127.0.0.1:8011 · 131072 tokens/request · DP4-EP4 (hetero recv 8,192, narrow<=32 fleet) · 512 fleet slots (128/rank) · 4 independent KV pools`

## 9. Basic Smoke Check (Narrow → Wide → Narrow)

In a second terminal against the running server:

```python
import concurrent.futures, json, os, urllib.request

BASE = "http://127.0.0.1:8011"
EXPECTED_PER_RANK = int(os.environ.get("EXPECTED_PER_RANK", "128"))
EXPECTED_FLEET = EXPECTED_PER_RANK * 4

with urllib.request.urlopen(f"{BASE}/v1/models", timeout=30) as resp:
    entry = json.loads(resp.read())["data"][0]
MODEL = entry["id"]
meta = entry.get("flare", {})
assert meta.get("max_concurrency") == EXPECTED_FLEET, meta
assert meta.get("max_concurrency_per_rank") == EXPECTED_PER_RANK, meta


def post_chat(content: str, max_tokens: int) -> int:
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    req = urllib.request.Request(
        f"{BASE}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return resp.status


def run_burst(label: str, n: int, max_tokens: int = 64) -> None:
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
        futs = [pool.submit(post_chat, f"{label} #{i}: reply briefly.", max_tokens) for i in range(n)]
        statuses = [f.result() for f in futs]
    assert all(s == 200 for s in statuses), (label, statuses)
    print(f"{label}: {len(statuses)}/{n} HTTP 200")


# Narrow (<= 32 fleet), cross into Wide (> 32 fleet), then confirm Narrow re-entry
run_burst("narrow-c1", 1, max_tokens=16)
run_burst("narrow-c32", 32, max_tokens=32)
run_burst("wide-c48", 48, max_tokens=64)
run_burst("narrow-reentry-c1", 1, max_tokens=16)
```

## 10. Known Caveats & Scope Notes

- **Snapshot status:** These three branches are un-rebased integration snapshots published for reproducibility so others can build and test the current dual-catalog DP4-EP4 stack without stitching together 20+ open and follow-up changes. They are not intended to be merged verbatim.
- **No GPU re-run of the squashed commits themselves:** The `hyperflare-inference` tree (`fa131ff674d464a2ed0014d4a006750d46f5db1a`) is unchanged from the integrated source branch; `hyperflare-recipes` (`04717b53aea21e16344574cb47ff3fb8e0d16e7b`) omits only two offline archive replay helpers (leaving all recipes, components, docs, and recipe/component tests intact); `flashinfer` (`a772841dddb0a3d906659f983cec19be7d9ddba6`) differs only in comment/docstring lines with AST-identical production modules. Full cold export and multi-GPU serving require a 4× SM120 PCIe host.
- **Optional Layer 2 qualifier:** See `qualify/deepseek41_dp_ep.py` (`python -m qualify.deepseek41_dp_ep --gpus 0,1,2,3 --dp-ep --max-concurrency-per-rank 64 --output /tmp/deepseek41-dp-ep.json`) for checkpoint-free EP All-to-All replay/parity and isolated `GraphExecutor` diagnostics.
- **Upstream alignment:** For single-GPU/TP standalone changes and staged feature-branch discussion, follow the separate open PRs authored by `fernandaspets` on `NVIDIA/hyperflare-inference`, `local-inference-lab/hyperflare-recipes`, and `local-inference-lab/flashinfer`.
