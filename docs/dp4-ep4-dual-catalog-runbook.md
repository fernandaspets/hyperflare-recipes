# DeepSeek-V4.1-Flash Dual-Catalog DP4-EP4 Verified Snapshot Runbook & Benchmarks (4× RTX PRO 6000 Blackwell, 240 W)

End-to-end runbook to clone, build, export, inspect, serve, and benchmark the **11 Dec 2026** verified **DeepSeek-V4.1-Flash dual-catalog DP4-EP4** (`C512` fleet = `128/rank × 4`, narrow `≤ 32` fleet, split speculation `W8/D7` with packed grammar masks) stack on 4× NVIDIA SM120 PCIe GPUs directly from three matching `fernandaspets/*` fork branches — with zero manual PR merging or patching.

> **Supersedes `dp4-ep4-dual-catalog-20261211`:** This **`dp4-ep4-dual-catalog-20261211-v2`** snapshot supersedes the earlier unverified `dp4-ep4-dual-catalog-20261211` branches (`hyperflare-inference` `4bc9823c`, `hyperflare-recipes` `ed9932bc`, `flashinfer` `faa53985`). Exporting `C512` on the earlier snapshot stopped during graph-catalog construction at `128` requests/rank because `PreparedCausalPrefixAllocation` was capped at `64`. This snapshot includes the capacity-`512` lift plus the non-TP16 IPC-slab `PCIeDmaAllReduce` counter fix, batched packed-grammar split-verifier draft-stride fix, and DP-EP Wide-cancel fleet-metric flush, and has been exported and served end to end through `C512` on 4× RTX PRO 6000 Blackwell at `240 W`.
>
> **Measurement scope (11 Dec 2026):** All numbers below are **Hyperflare (`flare`)** measurements built from the pinned serving commit below (`ddd1ae1f90544c4e96e4c600afa7e36d9a937bcb`). All three benchmark suites in [Section 9](#9-measured-benchmarks-hyperflare-only) are complete on the verified `C512` core: the extended `C1–C512 × 0–128k` community benchmark sweep (`49/50` cells + `8k–128k` prefill scouts, peaking at `7,442.9 tok/s` at `C512`, `ctx = 0`), the full `9/9`-rung warm multi-turn real-trace replay ladder (`C1–C512`, `0` failed turns, peaking at `8,182.0 tok/s` at `C512`), and the unmodified `lil-bench --profile standard` (`standard/1`) run (`11/11` measurements, `0` failed cells). All pinned code commit and tree SHAs across all three repositories remain unchanged.

## 1. Snapshot Branches and Pinned SHAs (11 Dec 2026)

Every repository uses the same branch name: **`dp4-ep4-dual-catalog-20261211-v2`**, sitting un-rebased directly on its tested upstream merge-base. Individual, reviewable PRs remain separate upstream.

| Repository (`fernandaspets/*`) | Branch | Commit SHA (Role) | Tree SHA | Un-rebased Upstream Base | Upstream `main` on 2026-12-11 (commits ahead) |
|---|---|---|---|---|---|
| [`fernandaspets/hyperflare-inference`](https://github.com/fernandaspets/hyperflare-inference/tree/dp4-ep4-dual-catalog-20261211-v2) | `dp4-ep4-dual-catalog-20261211-v2` | `d0e973feb458e1a9ed61b690a80ba6d47b621cbd` *(`HEAD~1`, exact exporter)* | `7776f485f9b1e30759ef87838b025168e2de9c12` | `ef4b69c780739b9ffdbd83069d5429ee63d8324f` | `8c50651b2687317dedc2231db56ac3cfdcc85016` (+22) |
| [`fernandaspets/hyperflare-inference`](https://github.com/fernandaspets/hyperflare-inference/tree/dp4-ep4-dual-catalog-20261211-v2) | `dp4-ep4-dual-catalog-20261211-v2` | `ddd1ae1f90544c4e96e4c600afa7e36d9a937bcb` *(`HEAD`, serving runtime)* | `ac23e54f67d3dd7c804338a04dcd7829330a8f8d` | `ef4b69c780739b9ffdbd83069d5429ee63d8324f` | `8c50651b2687317dedc2231db56ac3cfdcc85016` (+22) |
| [`fernandaspets/hyperflare-recipes`](https://github.com/fernandaspets/hyperflare-recipes/tree/dp4-ep4-dual-catalog-20261211-v2) | `dp4-ep4-dual-catalog-20261211-v2` | `019a0e37b8e2e9a35282b5e269d5c642b0b113b2` *(`HEAD~2`, code; `HEAD~2..HEAD` touch only this file)* | `aee4f30b10997398ff9237863172246d2663c8b2` | `736d766dabea54877cd455f96f8af41669177765` | `0cca448a0e119d18f046511374be3aae29caba1d` (+12) |
| [`fernandaspets/flashinfer`](https://github.com/fernandaspets/flashinfer/tree/dp4-ep4-dual-catalog-20261211-v2) | `dp4-ep4-dual-catalog-20261211-v2` | `dd5c0a8c99802df5589e75b8860b4c3d66563310` *(`HEAD`, code)* | `dc38d2288afd45b1d03fa0c1e04bd7ce8620dedb` | `0ac499ae0a026279817e8c25667d22e69c3ed60b` | `4fccc5b6db9ac87e5b1b40e95a4da13b8889e282` (+16) |

*Note on `hyperflare-inference` `HEAD~1` vs. `HEAD`:* The verified `C512` core was exported with the `HEAD~1` tree (`7776f485f9b1e30759ef87838b025168e2de9c12`), and every benchmark number in [Section 9](#9-measured-benchmarks-hyperflare-only) was served with the native `flare` binary compiled from `HEAD` (`ac23e54f67d3dd7c804338a04dcd7829330a8f8d`). The diff `HEAD~1..HEAD` touches only three runtime files (`helios/src/server/runtime.rs`, `helios/src/server/runtime/dp_ep_runtime.rs`, `helios/src/server/split_speculative.rs`, `+522/-24`); `ignition/`, `heliopause/`, `helios/src/core/`, `helios/src/execution/`, `Cargo.toml`, `Cargo.lock`, `pyproject.toml`, and `uv.lock` are byte-for-byte identical. [Section 5](#5-build-the-python-environment-flare_heliopause-and-native-flare) installs the exporter directly from `HEAD~1` (matching the verified export commit-for-commit) and builds `flare` from `HEAD`.

### What Changed Beyond `dp4-ep4-dual-catalog-20261211`

- **`hyperflare-inference`** (`133` files, `+74,221/-3,848` over `ef4b69c780739b9ffdbd83069d5429ee63d8324f`):
  - `HEAD~1` (`d0e973fe`) carries everything in `4bc9823c` (`FORMAT_VERSION = 2`, `ABI_VERSION = 6`, `REQUEST_LANES = 512`, plus the capabilities of open PRs `#857`, `#891`, `#892`, `#901`, `#902`, `#913`–`#917`, `#936`–`#939` and closed `#940`), and adds adaptive backoff for unstripped sub-page open-reasoning interior prefix anchors, cgroup-v2 clean reclaimable `inactive_file` accounting during preparation worker admission, overlap of chained split bid work behind verify + chunked prefix hashing, and causal per-rung yield calibration with split-depth calibration limits.
  - `HEAD` (`ddd1ae1f`) adds tail-concentrated 8-bin conditional confidence smoothing in split-depth forecasting and flushes DP-EP Wide fleet metrics before Narrow re-entry with pending-drain reporting (fixing stale `flare_active_requests` after simultaneous Wide stream cancellations so idle-drain barriers pass cleanly above `C32`).
- **`hyperflare-recipes`** (`65` code files, `+19,637/-564` over `736d766dabea54877cd455f96f8af41669177765`):
  - Carries everything in `8dd03c1b` (including `#257`, `#265`, and `#266`), and adds: lifting `PreparedCausalPrefixAllocation` request capacity from `64` to `512` (unblocking `128/rank` catalog construction), snapshotting async auxiliary-stream inputs before dispatch in collectives and parallel drafting, dropping over-allocated parallel-draft execution rows and verify preparation scratch on SM120, configurable split speculative draft depth, L2 row striping for probability normalization, direct read-only CUDA Triton chain verification, `benchmark_call` on `PreparedFusedSwiGLUDown`, and preserving full draft-row stride (`eff_width = logical_width`) on batched (`batch > 1`) packed-grammar split verifiers so draft slices stay zero-copy views of `SplitProposalStorage.drafts`.
- **`flashinfer`** (`191` files, `+60,389/-6,381` over `0ac499ae0a026279817e8c25667d22e69c3ed60b`):
  - Carries everything in `faa53985` (including `#275`, `#306`, `#307`, and producer-warp TMA sync matching upstream `#351`), and adds: warp-cooperative ballot patching for inline 1-bit CSF exceptions, runtime `live_tokens` bounding for prequant W4A8 MoE route/zero kernels, static lazy re-export resolution in `b12x/_lib/source_dependencies.py` without inspecting `sys.modules`, and moving non-TP16 `PCIeDmaAllReduce` monotonic send/wait counters into the zero-initialized IPC shared slab (preventing a boot-time hang on narrow prefills `>= 512` tokens when peer-slab resets clear `_flags` while standalone counter tensors retain warmup counts).

## 2. Reference Hardware & OS Setup

All export timings and benchmark measurements in this runbook were collected on the following single-node host (verified 11 Dec 2026):

| Component | Configuration |
|---|---|
| **GPUs** | 4× NVIDIA RTX PRO 6000 Blackwell Workstation Edition (SM120 / `gb202`; host GPU indices `2–5`, exposed as `0–3` inside the benchmark environment), PCIe Gen4 x16 host link (Gen5-capable device; idle P8 drops to Gen1 x16), resized BAR1 enabled, persistence mode enabled |
| **Observed PCIe / P2P** | Single-card pinned H2D `25.5–25.6 GiB/s`, D2H `24.8–24.9 GiB/s`; P2P `0 → {1, 2, 3}` `26.2 GiB/s` (measured before export with PyTorch `2.14.1+cu132`) |
| **NVIDIA Driver** | `615.71.09` |
| **GPU Power Limit** | **240 W** per card (`sudo nvidia-smi -pl 240`, active across all 4 cards during both export and serving) |
| **GPU Clock Offsets** | **+250 MHz core / +6000 MHz memory** offsets applied at the host level (`nvidia-smi` reports current memory clock `16,365 MHz` and max SM clock `3,337 MHz`; see note below) |
| **CPUs** | 2× AMD EPYC 72F3 (Zen 3 Milan, 8 cores / 16 threads per socket, 32 threads total), `1.5 GHz` min, boost enabled up to `4.1 GHz`, `performance` governor, `256 MiB` L3 per socket (`512 MiB` total) |
| **Motherboard & Topology** | Supermicro H12DSG-O-CPU, 2 NUMA nodes (`node0`: CPUs `0–7, 16–23`; `node1`: CPUs `8–15, 24–31`; all 4 GPUs sit on NUMA `node1`), `iommu=pt`, resized BAR1 |
| **System Memory** | 512 GB DDR4-3200 ECC RDIMM (`16 × 32 GB` Micron dual-rank registered DIMMs — 8 channels per socket, 1 DIMM per channel; configured at `3200 MT/s`, `1.2 V`; `503 GiB` reported usable by Linux) |
| **OS & Kernel** | Ubuntu `24.04.5` LTS, Linux kernel `7.0.0-38-generic` (`x86_64`) |

Apply the power cap before reproducing benchmark numbers (adjust `-i` to match the four target GPU indices on your host):

```sh
sudo nvidia-smi -pm 1
sudo nvidia-smi -i 0,1,2,3 -pl 240
nvidia-smi --query-gpu=index,name,power.limit,clocks.max.sm,clocks.current.memory,pcie.link.gen.max,pcie.link.width.max --format=csv
```

*Clock-offset note:* The `+250 MHz` core / `+6000 MHz` memory offsets were configured directly on the bare-metal host outside the benchmark container (resulting in `nvidia-smi` reporting `16,365 MHz` memory clock and `3,337 MHz` max SM clock). Because the exact host service/command line (e.g., an NVML `nvmlDeviceSetGpcClkVfOffset` / `nvmlDeviceSetMemClkVfOffset` script vs. `nvidia-settings`) is not recorded verbatim inside the benchmark environment, apply equivalent offsets using your platform's GPU tuning tool if matching the clocks exactly; expect slightly different throughput at stock clocks or higher power limits.

## 3. Architecture & Software Prerequisites

A single dual-catalog DP4-EP4 core (`gb202-dp4ep4-<YYYYMMDDHHMM>`, deployment ID `gb202-dp4ep4`) bundles two captured CUDA-graph families over shared EP-sharded routed experts (`96/rank` of `384`), independent per-rank KV pools, a single shared read-only host Engram mapping across the four ranks, and speculative RNG state:

- **Narrow (`narrow-*`):** Tensor-Parallel Attention + EP-local MoE used when simultaneous fleet concurrency is at or below `--dp-ep-narrow-max-fleet-concurrency` (`32` below).
- **Wide (unprefixed):** Data-Parallel Attention + Expert-Parallel MoE (`b12x.comm.pcie.EpAllToAll`) used above the narrow ceiling up to `4 × --max-concurrency-per-rank` (`4 × 128 = 512` fleet slots below).
- **Split speculation + packed grammar masks:** `--speculative-schedule split --packed-grammar-mask` compiles paired `packed-proposal*` and `packed-verify*` graphs at grammar width `8` and max draft depth `7` (`--speculative-token-capacity 1024`, `--speculative-graph-budget 64`), yielding `200` captured execution graphs per rank on this build.

### Software Prerequisites

- Python `3.12` (`>=3.12,<3.13`), [`uv`](https://docs.astral.sh/uv/), Rust toolchain `>= 1.88`, OpenSSL and `liburing` development headers/libraries, and `jq`.
- Sufficient host RAM (~512 GB recommended for `C512` compilation + host-mapped Engram) and fast local NVMe storage (`~502 GB` apparent size for the exported core package, plus Hugging Face checkpoint cache and kernel/Inductor caches).
- Local or Hub access to `deepseek-ai/DeepSeek-V4.1-Flash-1017` pinned at revision `1bae0e1088993b9b82de08f59de5be5a34e42170`.

Key Python package versions locked in `hyperflare-inference/uv.lock` (identical on `d0e973fe` and `ddd1ae1f`):
`torch==2.14.1+cu132`, `torchvision==0.29.1+cu132`, `triton==3.8.0`, `transformers==5.23.0`, `nvidia-cutlass-dsl==4.8.1`, `nvidia-cublas==13.11.0.59`, `apache-tvm-ffi==0.1.16`, `cuda-python==13.3.1`, `cuda-bindings==13.3.1`, `rich==15.0.0`, `safetensors==0.8.0`.

## 4. Clone and Verify the Three Snapshot Branches

```sh
set -euo pipefail
export WORK=/path/to/dp4ep4-work
export BRANCH=dp4-ep4-dual-catalog-20261211-v2
mkdir -p "$WORK/bin"

git clone --branch "$BRANCH" --single-branch https://github.com/fernandaspets/hyperflare-inference.git "$WORK/rt"
git clone --branch "$BRANCH" --single-branch https://github.com/fernandaspets/hyperflare-recipes.git "$WORK/recipes"
git clone --branch "$BRANCH" --single-branch https://github.com/fernandaspets/flashinfer.git "$WORK/fi"

# Verify pinned commits and trees:
#   rt HEAD~1 = exact exporter commit; rt HEAD = exact serving commit
#   recipes HEAD~2 = code commit; recipes HEAD~2..HEAD touch only this runbook
test "$(git -C "$WORK/rt" rev-parse 'HEAD~1')" = "d0e973feb458e1a9ed61b690a80ba6d47b621cbd"
test "$(git -C "$WORK/rt" rev-parse 'HEAD~1^{tree}')" = "7776f485f9b1e30759ef87838b025168e2de9c12"
test "$(git -C "$WORK/rt" rev-parse HEAD)" = "ddd1ae1f90544c4e96e4c600afa7e36d9a937bcb"
test "$(git -C "$WORK/rt" rev-parse 'HEAD^{tree}')" = "ac23e54f67d3dd7c804338a04dcd7829330a8f8d"
test "$(git -C "$WORK/recipes" rev-parse 'HEAD~2')" = "019a0e37b8e2e9a35282b5e269d5c642b0b113b2"
test "$(git -C "$WORK/recipes" rev-parse 'HEAD~2^{tree}')" = "aee4f30b10997398ff9237863172246d2663c8b2"
test "$(git -C "$WORK/recipes" diff --name-only 'HEAD~2..HEAD')" = "docs/dp4-ep4-dual-catalog-runbook.md"
test "$(git -C "$WORK/fi" rev-parse HEAD)" = "dd5c0a8c99802df5589e75b8860b4c3d66563310"
test "$(git -C "$WORK/fi" rev-parse 'HEAD^{tree}')" = "dc38d2288afd45b1d03fa0c1e04bd7ce8620dedb"
echo "All three snapshot checkouts verified."
```

*(Append `--depth 4` to each `git clone` if you want minimal history while keeping `HEAD~2` and the upstream merge-base intact across all three repositories.)*

## 5. Build the Python Environment, `flare_heliopause`, and Native `flare`

Use a **fresh** Python `3.12` virtual environment. If OpenSSL or `liburing` headers/libraries live outside `/usr`, export `OPENSSL_DIR`, `OPENSSL_LIB_DIR`, `OPENSSL_INCLUDE_DIR`, `PKG_CONFIG_PATH`, and `LD_LIBRARY_PATH` first.

```sh
set -euo pipefail
export V="$WORK/venv"
export BRANCH=dp4-ep4-dual-catalog-20261211-v2

# 1. Populate the locked base environment from hyperflare-inference/uv.lock
UV_PROJECT_ENVIRONMENT="$V" uv sync --locked --python 3.12 --project "$WORK/rt" --extra prepare

# 2. Check out the exact verified exporter tree (HEAD~1) to install ignition and flare_heliopause
git -C "$WORK/rt" checkout --detach d0e973feb458e1a9ed61b690a80ba6d47b621cbd

# 3. Install FlashInfer (non-editable; installs both flashinfer and b12x), recipes (editable),
#    ignition (editable), and rebuild flare_heliopause natively (required since its version stays 0.1.0).
#    Set BUILD_NVEP=0 when installing FlashInfer to skip the optional NVEP/NIXL-EP native build.
VIRTUAL_ENV="$V" uv pip install --python "$V/bin/python" --no-deps "$WORK/fi"
VIRTUAL_ENV="$V" uv pip install --python "$V/bin/python" --no-deps -e "$WORK/recipes" -e "$WORK/rt"
VIRTUAL_ENV="$V" uv pip install --python "$V/bin/python" --no-deps "$WORK/rt/heliopause"

# 4. Verify module origins and the pre-GPU manifest validator binding
"$V/bin/python" -c '
import b12x, flashinfer, flare_heliopause, hyperflare_recipes, ignition
for m in (b12x, flashinfer, flare_heliopause, hyperflare_recipes, ignition):
    print(f"{m.__name__}: {m.__file__}")
assert hasattr(flare_heliopause, "export_validate_preparation_manifest")
'

# 5. Switch back to branch HEAD (serving runtime) and build the native flare CLI binary.
#    Because $WORK/rt is installed editable, keep HEAD~1 checked out while running Step 6
#    if you want to reproduce the exporter commit literally; ignition/ and heliopause/ are
#    byte-for-byte identical between HEAD~1 and HEAD.
git -C "$WORK/rt" checkout "$BRANCH"
CARGO_TARGET_DIR="$WORK/rt/target" cargo build --locked --release --manifest-path "$WORK/rt/flare-cli/Cargo.toml"
cp "$WORK/rt/target/release/flare" "$WORK/bin/flare"
export F="$WORK/bin/flare"
sha256sum "$F"
```

*Environment note:* Leave `CUDA_VISIBLE_DEVICES`, `B12X_*`, `FLARE_*`, and `FLASHINFER_*` unset during export. In particular, leave `B12X_DYNAMIC_DETERMINISTIC_OUTPUT`, `B12X_SM120_CONSUMER_PDL`, `B12X_SM120_DSMEM_SPLIT`, and `B12X_TC_GEMV_DSMEM_SPLIT` unset — SM120 PDL and automatic DSMEM cluster sizing already default on in this FlashInfer snapshot, and overriding them alters `b12x` forward-cache keys.

## 6. Configure and Export the Dual-Catalog DP4-EP4 Core (C512, `128/rank × 4`)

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

Run the export on GPUs `0-3` (add `HF_HUB_OFFLINE=1` once the checkpoint revision is cached inside `$WORK/hub-cache`; if seeding `kernel_cache` from an older directory, copy it first with `cp --reflink=auto -a <old-kc> "$WORK/kernel-cache"` rather than mutating it in place):

```sh
set -euo pipefail
export CKPT="deepseek-ai/DeepSeek-V4.1-Flash-1017@1bae0e1088993b9b82de08f59de5be5a34e42170"
unset CUDA_VISIBLE_DEVICES

# Verified on 32 host CPU threads with --compile-workers 12 (adjust to match CPU count and RAM).
# Add --reuse-weights only when $WORK/core-cache is seeded from a hard-link copy of an existing
# DeepSeek-V4.1-Flash core for the exact same checkpoint revision, layout (interleaved), and CSF encoding.
"$V/bin/ignition" export \
  "$CKPT" \
  --gpus 0-3 \
  --config "$WORK/flare.toml" \
  --compile-workers 12 \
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

- **`--ep-combine-codec mxfp8` vs. `bf16`:** This runbook pins `mxfp8` to quantize EP All-to-All combine payloads over PCIe (`~1.94×` less combine wire traffic than `bf16`). The recipe default on `019a0e37` is lossless `bf16`; swap to `--ep-combine-codec bf16` if you prefer unquantized combine.
- **`--mla-compute-mode bf16`:** Explicit pin matching `DeepSeek41Parameters.mla_compute_mode = "bf16"`. Passing `auto` resolves to `fp8` inside `b12x` compressed sparse MLA tuning.
- **Defaults applied automatically:** `expert_scale_compression = "csf"` and `image_concurrency = 4`.
- **Fail-closed checks:** Under `--dp-ep`, passing bare `--max-concurrency`, setting `--dp-ep-narrow-max-fleet-concurrency` above `--max-concurrency-per-rank`, or passing the legacy `--dp-ep-narrow-lanes` flag is rejected on CPU before weight loading.
- **Development signing key:** Omitting `[publishing]` in `$WORK/flare.toml` generates `development-signing-key.pem` and `development-publisher.json` beside `$WORK/flare.toml` and writes the signed core to `$WORK/core-cache/models/deepseek-ai_2FDeepSeek-V4.1-Flash-1017/gb202-dp4ep4-<YYYYMMDDHHMM>` (`/` is encoded as `_2F`).
- **Observed export timings (4× RTX PRO 6000 Blackwell @ `240 W`, `--compile-workers 12`):**

| Export Stage | Warm Cache + `--reuse-weights` (verified build) | Cold-Cache Reference |
|---|---:|---:|
| Prepare and tune kernels (`1,247` entries) | `310.8 s` (`1,232` cached, `15` measured, `0` compiled) | `8,145.6 s` (`11,195` measured, `1,468` compiled) |
| Compile model forwards (`44/44`) | `434.2 s` (`12` workers) | `989.8 s` (`12` workers) |
| Load and warm compiled forwards (`173/173`) | `741.8 s` | `784.3 s` |
| Prepare serving graphs (`200/200`) | `335.5 s` | `326.5 s` |
| Export native core | `90.0 s` (`2.2 s` weight reuse) | `394.6 s` (`120.3 s` fresh weight materialization) |
| **Total wall time** | **`2,135 s` (`35.6 min`, exit `0`)** | ~`3.0 h`* |

  *\*Cold-cache reference figures are taken from the preceding cold-tuning and fresh-export passes of the same `200`-graph configuration (`10,641 s` sum of the five stages above, excluding ~`50 s` checkpoint load).*

  Serialized output: `200` graphs per rank (`9,064` functions, `5,487` modules, `220.6 MB` serialized graphs), `~83.9 GB` published data per rank (`82,991,413,832 B` cached + `~912 MB` fresh), and `202.8 GB` shared host data (`202,758,032,400 B`), `~502 GB` apparent total package size (`186` files including `publisher.json`). *(The verified export artifact's `model.safetensors` SHA-256 is `00dc5230555d75cd4956230f871ffed31b9bbf91391a145ab65403bb0849c584`; fresh exports will differ due to export timestamp, development signature, and tuned graph payloads. One `kernel argument scan … no active recorded allocation` warning per rank during export is expected and benign.)*

## 7. Inspect the Exported Core

Replace `<YYYYMMDDHHMM>` with the exported directory timestamp:

```sh
set -euo pipefail
export F="$WORK/bin/flare"
export CORE="$WORK/core-cache/models/deepseek-ai_2FDeepSeek-V4.1-Flash-1017/gb202-dp4ep4-<YYYYMMDDHHMM>"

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
assert len(graphs) == 200, len(graphs)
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
    f"total={len(graphs)} wide={len(wide_graphs)} narrow={len(narrow_graphs)} fp={fp}"
)
PY
```

## 8. Serve with Native `flare run`

Ensure `ulimit -n` is at least `8192` when serving up to `512` concurrent streaming connections. Typical cold-process startup (with weights in page cache) on the reference host is `52–57 s`.

```sh
set -euo pipefail
ulimit -n 8192
unset CUDA_VISIBLE_DEVICES
export DEV_KEY_FINGERPRINT="$(jq -r '.core.publisher.fingerprint' "$WORK/dual-inspect.json")"

"$F" run "$CORE/model.safetensors" \
  --publisher-keys "$WORK/development-publisher.json" \
  --dangerously-approve-key "$DEV_KEY_FINGERPRINT" \
  --dangerously-accept-publisher local-development \
  --gpus 0,1,2,3 \
  --host 127.0.0.1 \
  --port 8011 \
  2>&1 | tee "$WORK/flare-dual-run.log"
```

- `flare run` defaults to the core's exported per-rank concurrency (`128/rank` = `512` fleet slots). Pass `--max-concurrency-per-rank <N>` to cap lower; bare `--max-concurrency` is rejected on DP-EP cores.
- Expected ready line:
  `http://127.0.0.1:8011 · 131072 tokens/request · DP4-EP4 (hetero recv 8,192, narrow<=32 fleet) · 512 fleet slots (128/rank) · 4 independent KV pools`

### Quick Smoke Check (Narrow Prefill ≥ 512 + Narrow → Wide → Narrow)

In a second terminal against the running server (also exercises prompts above `512` tokens so the IPC-slab `PCIeDmaAllReduce` narrow prefill path is verified):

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


# Verify narrow prefill across the 256 -> 512 -> 2048 -> 4096+ bucket boundaries
for words in (80, 160, 320, 1500, 4500):
    prompt = " ".join(str((i * 37) % 997) for i in range(words))
    assert post_chat(f"Count note: {prompt}\nReply with OK.", 32) == 200
print("narrow prefill bucket probe OK")

# Narrow (<= 32 fleet), cross into Wide (> 32 fleet), then confirm Narrow re-entry
run_burst("narrow-c1", 1, max_tokens=16)
run_burst("narrow-c32", 32, max_tokens=32)
run_burst("wide-c48", 48, max_tokens=64)
run_burst("narrow-reentry-c1", 1, max_tokens=16)
```

## 9. Measured Benchmarks (Hyperflare Only)

All results below were measured on the [Section 2](#2-reference-hardware--os-setup) host (4× RTX PRO 6000 Blackwell Workstation Edition, PCIe Gen4 x16, **240 W** power cap per card, **+250 MHz core / +6000 MHz memory** offsets, driver `615.71.09`, 2× EPYC 72F3, 512 GB DDR4-3200 ECC) serving the `C512` `mxfp8`-combine core exported from `d0e973fe` / `019a0e37` / `dd5c0a8c` with native `flare` built from **`ddd1ae1f90544c4e96e4c600afa7e36d9a937bcb`** (binary built with `cargo build --locked --release`).

### 9.1 Extended `llm-inference-bench` Sweep (`C1–C512 × ctx 0–128k`)

Run against a single boot of `flare` (`49/50` cells measured, benchmark exit `0`, clean server exit `0`; elapsed ~`33.7 min`) using a DP-EP `C1–C512` extension branch based on [`local-inference-lab/llm-inference-bench`](https://github.com/local-inference-lab/llm-inference-bench) `v0.9.2` (`13ffdf58`) that adds soft `RLIMIT_NOFILE` raising, wave launch pacing (`64`/wave above `C64`), wider `httpx` connection pools, Flare `/v1/models` `max_concurrency` / `dp_size` auto-detection, two-stage bounded DP-EP prefix warm waves (leaving the `C=1` integrated prefill scouts untouched), scaled high-concurrency warmup timeouts, and metrics-scrape / idle-drain retry guards:

```sh
ulimit -n 8192
python llm_decode_bench.py \
  --host 127.0.0.1 --port 8011 \
  --concurrency 1,2,4,8,16,32,64,128,256,512 \
  --contexts 0,16k,32k,64k,128k \
  --max-tokens 8192 \
  --duration 30 \
  --display-mode plain \
  --resume \
  --no-calibration-cache \
  --output "$WORK/bench-c1-c512.json"
```

*(`--resume` was passed as a safety flag and did not trigger; the entire sweep completed on the first boot.)*

#### Prefill Scouts (`C = 1`)

| Prompt Length | `8k` | `16k` | `32k` | `64k` | `128k` |
|---|---:|---:|---:|---:|---:|
| **Throughput (tok/s)** | `21,377` | `21,378` | `21,367` | `21,050` | `20,347` |

#### Decode Summary at `ctx = 0`

| Concurrency (`C`) | Aggregate (tok/s) | Per-User (tok/s) | TTFT p50 (ms) | ITL p50 (ms) | Mean Spec Accept |
|---:|---:|---:|---:|---:|---:|
| `1` | `316.4`* | `310.6` | `20.0` | `3.2` | `2.35` |
| `2` | `492.2` | `239.3` | `3.4` | `4.1` | `2.39` |
| `4` | `752.8` | `183.3` | `6.3` | `6.0` | `2.65` |
| `8` | `961.1` | `121.6` | `9.6` | `8.2` | `2.20` |
| `16` | `1,336.4` | `85.2` | `19.0` | `11.6` | `2.25` |
| `32` | `1,813.5` | `58.3` | `36.6` | `17.2` | `2.22` |
| `64` | `2,705.2` | `43.6` | `71.2` | `23.0` | `2.17` |
| `128` | `3,946.2` | `31.6` | `122.3` | `31.5` | `2.14` |
| `256` | `5,553.0` | `22.3` | `228.5` | `44.7` | `2.20` |
| `512` | **`7,442.9`** | `14.8` | `396.9` | `67.8` | `2.14` |

*\*Single `30 s` `C = 1` cells exhibit noticeable variance tracking speculative acceptance: an immediately preceding boot of the identical `flare` binary measured `377.8 tok/s` at `ctx = 0` (accept `2.95`, TTFT p50 `20.1 ms`, ITL p50 `2.8 ms`), `326.4` at `16k`, and `314.3` at `32k` before exiting on the intermittent event-duration error at `C = 1`, `64k` described in [Section 10](#10-known-issues--caveats).*

#### Aggregate Decode Throughput by Context Length (tok/s)

| Concurrency (`C`) | `0` | `16k` | `32k` | `64k` | `128k` |
|---:|---:|---:|---:|---:|---:|
| `1` | `316.4` | `318.3` | `320.1` | `320.8` | `307.9` |
| `2` | `492.2` | `499.8` | `518.6` | `515.0` | `475.5` |
| `4` | `752.8` | `705.0` | `698.6` | `710.2` | `700.0` |
| `8` | `961.1` | `958.2` | `973.1` | `961.8` | `950.7` |
| `16` | `1,336.4` | `1,334.8` | `1,324.4` | `1,312.3` | `1,294.7` |
| `32` | `1,813.5` | `1,754.7` | `1,768.7` | `1,792.6` | `1,745.0` |
| `64` | `2,705.2` | `2,650.3` | `2,643.3` | `2,666.9` | `2,639.9` |
| `128` | `3,946.2` | `3,878.3` | `3,919.9` | `3,869.3` | **ERROR: loop**† |
| `256` | `5,553.0` | `5,458.6` | `5,417.6` | `5,359.6` | `5,297.6` |
| `512` | **`7,442.9`** | `7,323.9` | `7,215.3` | `7,230.3` | `—`‡ |

*† `C = 128`, `128k` was invalidated by the benchmark client's exact output-loop guard on stream 7 (`70` cycles, period `62` characters). The server stayed healthy with zero server-side errors, and `C = 256`, `128k` ran cleanly immediately afterward.*  
*‡ Skipped automatically by the benchmark client because `512 × 128k` exceeds available KV cache capacity.*

### 9.2 Warm Multi-Turn Real-Trace Replay Ladder (`C1–C512`)

Measured with a private multi-turn tool-calling trace replay harness (one fresh `flare` boot per rung, `90 s` steady-state measurement window after `2` warm turns per concurrency slot, replicated across slots, seed `0`, strict response validation, `240 W` cap). All `9/9` rungs exited `0` with `0` failed turns, `0` server errors, and `0` recurrences of the event-duration error. Because the replay corpus is private, treat this table as complementary real-workload telemetry alongside the reproducible synthetic sweeps in [Section 9.1](#91-extended-llm-inference-bench-sweep-c1c512--ctx-0128k) and [Section 9.3](#93-unmodified-lil-bench-standard-profile-standard1).

| Concurrency (`C`) | Window Output (tok/s) | Turns Completed (`90 s`) | TTFT p50 / p95 (ms) | E2E p50 / p95 (ms) | Lane Decode p50 (tok/s) | KV Free at Window | Cached Prefix | Length Cuts | Schema-Invalid |
|---:|---:|---:|---|---|---:|---:|---:|---:|---:|
| `1` | `409.5`* | `66` *(+1 late)* | `105.6 / 291.5` | `640.8 / 4,585.2` | `459.18` | `99.8%` | `94.3%` | `0` | `0` |
| `4` | `709.5` | `110` *(+4 late)* | `151.4 / 553.5` | `1,416.9 / 10,231.1` | `193.01` | `98.9%` | `93.9%` | `1` | `0` |
| `8` | `764.7` | `131` *(+8 late)* | `253.9 / 1,576.8` | `2,699.2 / 14,613.6` | `115.29` | `98.0%` | `94.7%` | `1` | `0` |
| `16` | `937.0` | `191` *(+15 late)* | `345.6 / 1,303.1` | `3,466.5 / 28,112.9` | `66.19` | `98.9%` | `92.7%` | `0` | `0` |
| `32` | `1,358.3` | `313` *(+30 late)* | `345.1 / 1,981.2` | `3,835.9 / 27,222.4` | `49.62` | `98.3%` | `96.2%` | `0` | `0` |
| `64` | `1,985.9` | `552` *(+58 late)* | `178.5 / 3,868.9` | `4,773.9 / 27,607.3` | `35.47` | `97.6%` | `97.5%` | `0` | `1` |
| `128` | `4,717.2` | `1,407` *(+118 late)* | `97.5 / 286.2` | `3,564.0 / 19,649.7` | `41.85` | `79.6%` | `99.99%` | `2` | `0` |
| `256` | **`6,532.0`** | `2,064` *(+240 late)* | `124.4 / 382.0` | `5,236.5 / 25,265.5` | `27.67` | `67.7%` | `99.97%` | `1` | `0` |
| `512` | **`8,182.0`** | `2,754` *(+495 late)* | `192.3 / 612.6` | `8,538.5 / 32,994.7` | `17.84` | `23.3%` | `99.99%` | `0` | `1` |

*\*At `C = 1`, the `409.5 tok/s` figure (`459.18 tok/s` median lane decode) reflects the active non-length-cut multi-turn trace mix inside a single `90 s` window, so it does not compare directly with the synthetic `C = 1`, `ctx = 0` cell in [Section 9.1](#91-extended-llm-inference-bench-sweep-c1c512--ctx-0128k) (`316.4 tok/s`).*

Additional ladder details (`453,744` total KV pages across the 4 ranks; `0` failed turns across `7,588` completed window turns, `2` schema-invalid out of `11,026` tool calls, and `5` length cuts):
- Warm-up and KV-pool observations: `C = 1` through `C = 64` executed `2` to `128` warm turns (`1.8`–`52.6 s`, `97.6%`–`99.8%` KV pages free before the window); `C = 128` warmed `1,180` turns in `479.0 s` (`361,307 / 453,744` KV pages free, `1,895` tool calls, `0` schema-invalid); `C = 256` warmed `2,360` turns in `757.3 s` (`307,159 / 453,744` KV pages free, `2,877` tool calls, `0` schema-invalid); and `C = 512` warmed `4,720` turns in `1,161.0 s` (`55 s` cold-process boot, `105,543 / 453,744` KV pages free, `4,339` tool calls, `1` schema-invalid, `0` length cuts).

### 9.3 Unmodified `lil-bench` Standard Profile (`standard/1`)

Run on a fresh boot of the same `ddd1ae1f` `flare` binary (`56.5 s` cold-process startup, GPUs `0–3` at `240 W`) using unmodified `lil-bench` `1.7.1` (`standard/1`, expanding to `--concurrency 1,8,16 --contexts 0,65536,131072 --duration 30.0 --max-tokens 2048 --standalone-prefill --prefill-contexts 32768,131072 --prefill-duration 20.0 --dp-size 4`). Completed with status **`complete`**, benchmark exit `0`, **`0` failed cells**, and clean server exit `0` (`--no-upload`, nothing uploaded):

```sh
lil-bench --url http://127.0.0.1:8011 --profile standard --no-upload --server-log "$WORK/flare-dual-run.log"
```

#### Standalone Prefill (Cold)

| Prompt Length | Throughput (tok/s) | TTFT (s) |
|---:|---:|---:|
| `32k` | **`21,151`** *(server Prometheus `flare_gpu_prefill`: `21,456`)* | `1.549` |
| `128k` | **`20,246`** | `6.474` |

#### Decode (`30 s` Cells, Warmed Prefix)

| Concurrency (`C`) | Context | Aggregate (tok/s) | Per-User (tok/s) | TTFT p50 (ms) | Mean Spec Accept | Status |
|---:|---:|---:|---:|---:|---:|---|
| `1` | `0` | **`302.3`** | `302.3` | `2` | `2.30` | `ok` |
| `1` | `64k` | `295.1` | `295.1` | `5` | `2.24` | `ok` |
| `1` | `128k` | `288.0` | `288.0` | `8` | `2.20` | `ok` |
| `8` | `0` | **`965.6`** | `120.7` | `14` | `2.20` | `ok` |
| `8` | `64k` | `966.0` | `120.8` | `15` | `2.21` | `ok` |
| `8` | `128k` | `946.6` | `118.3` | `19` | `2.17` | `ok` |
| `16` | `0` | **`1,382.4`** | `86.4` | `18` | `2.25` | `ok` |
| `16` | `64k` | `1,326.9` | `82.9` | `42` | `2.19` | `ok` |
| `16` | `128k` | `1,316.9` | `82.3` | `67` | `2.19` | `ok` |

*Environment notes:* Decode TTFTs at `64k`/`128k` are low because `lil-bench` warms the context prefix before each decode cell. Because `flare` ran as a bare host process (outside Docker) and the benchmark venv had no NVML binding, `lil-bench` skipped `p2pmark`, reported `the Flare image is unknown (no container)` and `the server's GPUs are unknown`, and marked `integrity` unverified; every cell reported throttle verdict `power_capped`, as expected under the `240 W` power limit.

## 10. Known Issues & Caveats

- **Intermittent `invalid speculative CUDA event duration` worker exit:** `Event::elapsed_ns` (`helios/src/cuda.rs:1460-1472`) returns an error whenever `cuEventElapsedTime` yields a non-finite or `<= 0.0` millisecond interval, and its caller (`helios/src/execution/transport.rs:1797-1803`) stores that error in `self.poison` and terminates the native worker. One boot of `ddd1ae1f` hit this once during the `C = 1`, `64k` cell (exiting with status `1`); the subsequent `11` consecutive full benchmark boots — the `49`-cell `C1–C512 × 0–128k` sweep (including `C = 1`, `64k` at `320.8 tok/s`), all `9` rungs (`C1–C512`) of the real-trace replay ladder, and the unmodified `lil-bench --profile standard` run — completed with zero recurrences. A fix to avoid poisoning the worker on a degenerate timing sample is in progress.
- **Benchmark exact-loop guard at `C = 128`, `128k`:** In [Section 9.1](#91-extended-llm-inference-bench-sweep-c1c512--ctx-0128k), stream 7 triggered `llm_decode_bench.py`'s repetition detector (`70` cycles of a `62`-character phrase: `" answers. Provide the questions too. Need answers. Tell me the"`), marking that single cell invalid (`loop_detected_during_measurement`). The server reported no error and proceeded normally through `C = 256` (`128k`) and `C = 512` (`64k`).
- **Minor non-functional differences on the published snapshot branches vs. the exact build checkout:**
  - `hyperflare-inference` `d0e973fe` (`7776f485f9b1e30759ef87838b025168e2de9c12`) and `ddd1ae1f` (`ac23e54f67d3dd7c804338a04dcd7829330a8f8d`) are byte-for-byte identical to the exporter and serving trees run on the host.
  - `hyperflare-recipes` `019a0e37` (`aee4f30b10997398ff9237863172246d2663c8b2`) omits only two offline private-archive replay helpers; all recipes, components, qualification utilities (including `qualify/deepseek41_dp_ep.py`), docs, and recipe/component tests are byte-for-byte identical.
  - `flashinfer` `dd5c0a8c` (`dc38d2288afd45b1d03fa0c1e04bd7ce8620dedb`) strips internal reference tags from comments/docstrings in five Python files only (AST-identical across all three modified production modules; docstring-only edits in two tests). All runtime semantics are unchanged; only source-text hashes change if reusing a forward cache created from unstripped source files.
- **Snapshot status & upstream alignment:** These un-rebased snapshot branches are published strictly for end-to-end reproducibility and are not intended to be merged verbatim. For standalone reviewable changes, follow the open PRs authored by `fernandaspets` on `NVIDIA/hyperflare-inference` (`#857`, `#891`, `#892`, `#901`, `#902`, `#913`–`#917`, `#936`–`#939`), `local-inference-lab/hyperflare-recipes` (`#257`, `#265`, `#266`), and `local-inference-lab/flashinfer` (`#275`, `#306`, `#307`).
