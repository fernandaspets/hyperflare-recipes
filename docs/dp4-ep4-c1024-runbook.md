# DeepSeek-V4.1-Flash Dual-Catalog DP4-EP4 C1024 Verified Snapshot Runbook & Benchmarks (4× RTX PRO 6000 Blackwell, 240 W + 450 W Projections)

End-to-end runbook to clone, build, export, inspect, serve, and benchmark the **12 Dec 2026** verified **DeepSeek-V4.1-Flash dual-catalog DP4-EP4 C1024** (`256/rank × 4 = 1,024` fleet slots, narrow `≤ 32` fleet, split speculation `W8/D7` with packed grammar masks, speculative token capacity `2,048`, hetero recv `12,288`) stack on 4× NVIDIA SM120 PCIe GPUs directly from three matching `fernandaspets/*` fork branches — with zero manual PR merging or patching.

> **Builds on `dp4-ep4-dual-catalog-20261211-v2`:** This **`dp4-ep4-c1024-20261212`** snapshot extends the verified `C512` `dp4-ep4-dual-catalog-20261211-v2` snapshot (`hyperflare-inference` `ddd1ae1f`, `hyperflare-recipes` `cc969a90`, `flashinfer` `dd5c0a8c`) to **`C1024`** (`256/rank`) with `-c<fleet>` cache-entry naming, zero-spill fused Triton speculative state commit through `batch <= 256` / `capacity <= 512`, row-width-sized PCIe EP All-to-All push kernels, longest-first W4A8 MoE `tile_m=128` expert scheduling, Narrow prefill/coalescing/trailing-anchor fixes, C512–C1024 host scaling, cache-line-padded coordinator barriers, 256-lane split-speculative hot-path optimization, the degenerate CUDA event-duration worker-poison fix, and the `test-tools`-gated CPU multi-turn warm-rung predictor (`dp_ep_trace_sim`). The `dp4-ep4-dual-catalog-20261211-v2` branches remain untouched as the verified `C512` baseline (with full `C1–C512 × 0–128k` sweep and unmodified `lil-bench --profile standard` results).
>
> **Measurement scope (12 Dec 2026):** All measured numbers below are **Hyperflare (`flare`)** measurements collected on 4× RTX PRO 6000 Blackwell Workstation Edition at **240 W** (except the explicitly marked **450 W** C512 reference run). All C1024 serving measurements use the native `flare` binary built from the pinned serving commit below (`abcf70008d88990d62a320797c52abaa154c6146`). On the first verified `C1024` (`256/rank`, `narrow<=32`, `d=7`) core at `240 W`, `flare` passed all smoke and correctness checks (`0` failed turns, `3,791/3,791` schema-valid tool calls, clean `flare exit 0`), but hit a **KV-cache / prefix-thrashing cliff** (`369,548` fleet KV pages = `−18.6%` vs. `C512`'s `453,744`, leaving only `0.78%` free at window open), yielding **`2,694.0 tok/s`** vs. **`8,182.0 tok/s`** at `C512` (`240 W`) and **`13,596.5 tok/s`** at `C512` (`450 W`). All **450 W C1024 projections** in [Section 9.4](#94-modeled-450-w-projections-cpu-simulator--not-gpu-measurements) are CPU-modeled projections from `dp_ep_trace_sim` assuming an un-thrashed `420k`-page (`105k/rank`) pool, explicitly labeled as projections alongside their C512 calibration errors and the `~50.5k`-page KV gap observed on silicon.

## 1. Snapshot Branches and Pinned SHAs (12 Dec 2026)

Every repository uses the same branch name: **`dp4-ep4-c1024-20261212`**, sitting un-rebased directly on its tested upstream merge-base. Each `fernandaspets/*` fork keeps `main` as its default branch; individual, reviewable PRs remain separate upstream.

| Repository (`fernandaspets/*`) | Branch | Commit SHA (Role) | Tree SHA | Un-rebased Upstream Base | Upstream `main` on 2026-12-12 (commits ahead) |
|---|---|---|---|---|---|
| [`fernandaspets/hyperflare-inference`](https://github.com/fernandaspets/hyperflare-inference/tree/dp4-ep4-c1024-20261212) | `dp4-ep4-c1024-20261212` | `2d00b14288144f5677c3250a09fd429831c2db8f` *(`HEAD~2`, exact exporter)* | `e91af88a825c3853bd3b583fab3de2e8a5baa2bd` | `ef4b69c780739b9ffdbd83069d5429ee63d8324f` | `1204b6d1e03941487feb877e937a622cb47aea5b` (+24) |
| [`fernandaspets/hyperflare-inference`](https://github.com/fernandaspets/hyperflare-inference/tree/dp4-ep4-c1024-20261212) | `dp4-ep4-c1024-20261212` | `abcf70008d88990d62a320797c52abaa154c6146` *(`HEAD~1`, exact serving runtime)* | `3527d8d685938ef962419fd01299041a3fe6fa3c` | `ef4b69c780739b9ffdbd83069d5429ee63d8324f` | `1204b6d1e03941487feb877e937a622cb47aea5b` (+24) |
| [`fernandaspets/hyperflare-inference`](https://github.com/fernandaspets/hyperflare-inference/tree/dp4-ep4-c1024-20261212) | `dp4-ep4-c1024-20261212` | `ac8e97f631bbdc20850896012f79a8963bd96e17` *(`HEAD`, `test-tools`-only CPU predictor update)* | `333fa175f78b814ff6a47f66901242a862ee6e8d` | `ef4b69c780739b9ffdbd83069d5429ee63d8324f` | `1204b6d1e03941487feb877e937a622cb47aea5b` (+24) |
| [`fernandaspets/hyperflare-recipes`](https://github.com/fernandaspets/hyperflare-recipes/tree/dp4-ep4-c1024-20261212) | `dp4-ep4-c1024-20261212` | `7ae968bbe5ade4892e3f2a7c9e63a8915d427465` *(`HEAD~1`, code; `HEAD` adds only this file)* | `12fe7a3fcb00ca63323e523e9dad73f9c99407c3` | `736d766dabea54877cd455f96f8af41669177765` | `d14ddc9c90bb98e4367119d809f8cb51c58a265e` (+21) |
| [`fernandaspets/flashinfer`](https://github.com/fernandaspets/flashinfer/tree/dp4-ep4-c1024-20261212) | `dp4-ep4-c1024-20261212` | `953336040f2aa637f4012191713d2f418bb95fd1` *(`HEAD`, code)* | `a2a143069769e0f70a52bf1402784ca48360c35c` | `0ac499ae0a026279817e8c25667d22e69c3ed60b` | `123e5bd3a79007d4718b2c6fa727197111ca9912` (+28) |

*Note on `hyperflare-inference` `HEAD~2` vs. `HEAD~1` vs. `HEAD`:*
- The verified `C1024` core was exported with `HEAD~2` (`2d00b142`, tree `e91af88a825c3853bd3b583fab3de2e8a5baa2bd`).
- Every `C1024` serving measurement in [Section 9](#9-measured-benchmarks--450-w-projections-hyperflare-only) was served with the native `flare` binary compiled from `HEAD~1` (`abcf7000`, tree `3527d8d685938ef962419fd01299041a3fe6fa3c`). The diff `HEAD~2..HEAD~1` touches only `17` files under `helios/` and `scripts/`; `ignition/`, `heliopause/`, `Cargo.lock`, `pyproject.toml`, and `uv.lock` are byte-for-byte identical.
- `HEAD` (`ac8e97f6`, tree `333fa175f78b814ff6a47f66901242a862ee6e8d`) touches strictly `5` `test-tools`-only files (`helios/src/server/trace_sim/{engine,metrics,mod,timing}.rs` and `scripts/dp_ep_predict_rung.py`, `+200/-43`) so readers can reproduce the `450 W` C1024 projections with VMM snapshot aliasing directly from branch `HEAD`. Because `trace_sim` is gated behind `#[cfg(all(feature = "runtime-core", feature = "test-tools"))]`, default `flare-cli` release builds compile zero bytes of `trace_sim` and are unaffected by `HEAD~1..HEAD`. [Section 5](#5-build-the-python-environment-flare_heliopause-and-native-flare) installs the exporter from `HEAD~2`, builds `flare` from `HEAD~1`, and optionally builds `dp_ep_trace_sim` from `HEAD`.

### What Changed Beyond `dp4-ep4-dual-catalog-20261211-v2`

- **`hyperflare-inference`** (`142` files, `+81,420/-3,884` over `ef4b69c780739b9ffdbd83069d5429ee63d8324f`):
  - `HEAD~2` (`2d00b142`, exporter): carries everything in `ddd1ae1f` (`FORMAT_VERSION = 2`, `ABI_VERSION = 6`, `REQUEST_LANES = 512`, plus the capabilities of open PRs `#857`, `#891`, `#892`, `#901`, `#902`, `#913`–`#917`, `#936`–`#939` and closed `#940`), and adds:
    - `-c<fleet>` concurrency-width suffix in exported DP-EP cache entry names (`gb202-dp4ep4-c1024-<YYYYMMDDHHMM>` in `helios/src/core/naming.rs` and `heliopause/src/export/{core,conversion}.rs`), preventing `C512` and `C1024` cores from colliding under the same cache key.
    - Narrow-width prefill and prefix improvements: compact `w128` packed-prefill guard, Narrow prefix/anchor fixes, periodic-refresh wall/yield/rate re-anchoring and `256`-step backoff cap in `DpEpSplitWorldController`, Narrow prefill-first scheduling, and lockstep Narrow in-flight prefix coalescing.
    - C512–C1024 host scaling: scaled HTTP worker runtime, `RenderedPrefixCache` `BTreeMap` LRU bounded up to `512 MiB`, and scaled `DpRouter` prefix directory (`1,048,576` entries at `C1024`).
    - Cache-line-padded DP-EP coordinator barriers and a lock-free steady-Wide ingress fast path in `helios/src/execution/dp_ep.rs`.
  - `HEAD~1` (`abcf7000`, serving runtime): adds:
    - Trailing-anchor decode-promotion fix (`helios/src/scheduler/{checkpoints.rs,.rs}`), stopping Decode `promote_request_anchor` from promoting probed `Endpoint` checkpoints and restoring `93–99%` endpoint-capture suppression on Narrow `C1–C32` workloads.
    - `256`-lane split-speculative hot-path optimization: inline `256`-lane causal rung matrix dispatch (plus precomputed calibration table above `256`) in `helios/src/server/split_speculative.rs`, `O(log N)` `UnconstrainedMaskCache` (`HashMap<String, BTreeMap<usize, usize>>`) eliminating `O(N^2)` linear mask scans in `helios/src/model/packing.rs`, and stack-allocated `ladder_packeds` in wide split-speculative wave loops.
    - Degenerate CUDA event-duration worker-poison fix (`helios/src/cuda.rs`, `helios/src/execution/transport.rs`): `Event::elapsed_ns` now returns `Ok(None)` on non-finite, `<= 0.0`, sub-nanosecond, or overflowing `cuEventElapsedTime` samples while still propagating CUDA driver errors, resolving the intermittent worker exit documented in the v2 snapshot.
    - `test-tools`-gated CPU multi-turn warm-rung predictor (`helios/src/server/trace_sim/`, `helios/tests/tools/dp_ep_trace_sim.rs`, `scripts/dp_ep_predict_rung.py`) driving Helios's live `RequestScheduler`, `DpRouter`, `decide_dp_ep_wave`, `SplitDepthController`, and `DpEpSplitWorldController` on CPU.
  - `HEAD` (`ac8e97f6`, `test-tools`-only): adds `dsv41-c1024-450w` and `dsv41-c2048-{240w,450w}` profiles, configurable `--draft-tokens`, VMM snapshot-page aliasing (`--snapshot-alias-pages`, default `33`), arrival-timestamp TTFT, and explicit iteration-cap errors to `dp_ep_trace_sim`.
- **`hyperflare-recipes`** (`66` code files, `+19,674/-566` over `736d766dabea54877cd455f96f8af41669177765`):
  - Carries everything in `019a0e37` (including `#257`, `#265`, and `#266`), and extends zero-spill fused Triton speculative state commit (`PreparedSpeculativeStateCommit._can_fuse_triton` in `hyperflare_recipes/components/speculation.py`) from `batch <= 128, state.capacity <= 128` to `batch <= 256, state.capacity <= 512` (`block_w <= 8` up to `2,048` elements, `num_warps >= 8` above `128`, `maxnreg=255`). Without this lift, every `256/rank` verify bucket silently falls back to `~30` unfused PyTorch ops (`208.9–239.6 us` vs. `6.1–30.9 us` fused on SM120 with `0` register spills).
- **`flashinfer`** (`193` files, `+61,960/-6,381` over `0ac499ae0a026279817e8c25667d22e69c3ed60b`):
  - Carries everything in `dd5c0a8c` (including `#275`, `#306`, `#307`, and IPC shared-slab `PCIeDmaAllReduce` counters), and adds:
    - Row-width-sized PCIe EP All-to-All dispatch/combine push threads (`320` threads for `H=5120`, up from fixed `256`) with 2-pass unrolled BF16 prefetch and inline UE8M0 scale staging (`flashinfer/experimental/b12x/comm/pcie/_ep_a2a_cute.py`), eliminating idle tail warps and extra staging barriers.
    - Longest-first W4A8 MoE `tile_m=128` expert scheduling (`sort_experts_desc=True`, descending by `(row_counts[e], -e)`) inside `PrequantRoutePlanCute` (`flashinfer/experimental/b12x/moe/_shared/kernels/prequant_route_cute.py`), reducing wave-tail load imbalance and improving multi-tile L2 reuse under skewed routing while keeping `tile_m=64` ascending.

## 2. Reference Hardware & OS Setup

All export timings and benchmark measurements in this runbook were collected on the following single-node host (same host as the `dp4-ep4-dual-catalog-20261211-v2` snapshot). Cards ran at **240 W** for every measured C1024 and Narrow `C1–C32` row; **450 W** applies only to the explicitly labeled C512 reference run ([Section 9.3](#93-measured-c512-reference-240-w-vs-450-w-v2-c512-core)) and the CPU-modeled projections ([Section 9.4](#94-modeled-450-w-projections-cpu-simulator--not-gpu-measurements)).

| Component | Configuration |
|---|---|
| **GPUs** | 4× NVIDIA RTX PRO 6000 Blackwell Workstation Edition (SM120 / `gb202`; host GPU indices `2–5`, exposed as `0–3` inside the benchmark environment), PCIe Gen4 x16 host link (Gen5-capable device; idle P8 drops to Gen1 x16), resized BAR1 enabled, persistence mode enabled |
| **Observed PCIe / P2P** | Single-card pinned H2D `25.5–25.6 GiB/s`, D2H `24.8–24.9 GiB/s`; P2P `0 → {1, 2, 3}` `26.2 GiB/s` (PyTorch `2.14.1+cu132`) |
| **NVIDIA Driver** | `615.71.09` |
| **GPU Power Limit** | **240 W** per card (`sudo nvidia-smi -pl 240`) for export and all `240 W` measured runs; **450 W** per card (`sudo nvidia-smi -pl 450`) only for the C512 `450 W` reference run and `450 W` projections |
| **GPU Clock Offsets** | **+250 MHz core / +6000 MHz memory** offsets (`nvidia-smi` reports `16,365 MHz` current memory clock and `3,337 MHz` max SM clock) |
| **CPUs** | 2× AMD EPYC 72F3 (Zen 3 Milan, 8 cores / 16 threads per socket, 32 threads total), `1.5 GHz` min, boost enabled up to `4.1 GHz`, `performance` governor, `256 MiB` L3 per socket (`512 MiB` total) |
| **Motherboard & Topology** | Supermicro H12DSG-O-CPU, 2 NUMA nodes (`node0`: CPUs `0–7, 16–23`; `node1`: CPUs `8–15, 24–31`; all 4 GPUs sit on NUMA `node1`), `iommu=pt`, resized BAR1 |
| **System Memory** | 512 GB DDR4-3200 ECC RDIMM (`16 × 32 GB` Micron dual-rank registered DIMMs — 8 channels per socket, 1 DIMM per channel; `3200 MT/s`, `1.2 V`; `503 GiB` reported usable by Linux) |
| **OS & Kernel** | Ubuntu `24.04.5` LTS, Linux kernel `7.0.0-38-generic` (`x86_64`) |

Apply the power cap before reproducing the `240 W` benchmark numbers (adjust `-i` to match the four target GPU indices on your host):

```sh
sudo nvidia-smi -pm 1
sudo nvidia-smi -i 0,1,2,3 -pl 240
nvidia-smi --query-gpu=index,name,power.limit,clocks.max.sm,clocks.current.memory,pcie.link.gen.max,pcie.link.width.max --format=csv
```

## 3. Architecture & Software Prerequisites

A single C1024 dual-catalog DP4-EP4 core (`gb202-dp4ep4-c1024-<YYYYMMDDHHMM>`, deployment ID `gb202-dp4ep4`) bundles two captured CUDA-graph families over shared EP-sharded routed experts (`96/rank` of `384`), independent per-rank KV pools, a single shared read-only host Engram mapping across the four ranks, and speculative RNG state:

- **Narrow (`narrow-*`, `62` graphs):** Tensor-Parallel Attention + EP-local MoE used when simultaneous fleet concurrency is at or below `--dp-ep-narrow-max-fleet-concurrency` (`32` below).
- **Wide (unprefixed, `144` graphs):** Data-Parallel Attention + Expert-Parallel MoE (`b12x.comm.pcie.EpAllToAll`) used above the narrow ceiling up to `4 × --max-concurrency-per-rank` (`4 × 256 = 1,024` fleet slots below).
- **Split speculation + packed grammar masks at full MTP7 width:** `--speculative-schedule split --packed-grammar-mask --mtp-draft-tokens 7 --speculative-token-capacity 2048 --speculative-graph-budget 64` compiles paired `packed-proposal*` and `packed-verify*` graphs at grammar width `8` and max draft depth `7` without truncating full `256 × 8 = 2,048` verification batches, yielding **`206`** captured execution graphs per rank (`10` wide + `7` narrow packed-proposal graphs, `64` wide + `28` narrow packed-verify graphs).
- **Heterogeneous receive capacity (`12,288`):** Raising `--ep-hetero-recv-tokens` from `8,192` to `12,288` allows `1 prefill (4,096) + 3 full verify (2,048) = 10,240 <= 12,288` or `2 prefills (8,192) + 2 full verify (2,048) = 12,288` without throttling concurrent decode riders.

### Software Prerequisites

- Python `3.12` (`>=3.12,<3.13`), [`uv`](https://docs.astral.sh/uv/), Rust toolchain `>= 1.88` (verified with `rustc 1.94.1`, CUDA `13.4.59`), OpenSSL and `liburing` development headers/libraries, and `jq`.
- Sufficient host RAM (~512 GB recommended for `C1024` compilation + host-mapped Engram + `512 MiB` HTTP prefix cache + `1,048,576`-entry router directory) and fast local NVMe storage (`~502 GB` apparent size for the exported core package, plus Hugging Face checkpoint cache and kernel/Inductor caches).
- File-descriptor limit `ulimit -n 16384` (or higher) on both server and client shells when serving `1,024` concurrent streaming connections.
- Local or Hub access to `deepseek-ai/DeepSeek-V4.1-Flash-1017` pinned at revision `1bae0e1088993b9b82de08f59de5be5a34e42170`.

Key Python package versions locked in `hyperflare-inference/uv.lock` (identical across `2d00b142`, `abcf7000`, and `ac8e97f6`):
`torch==2.14.1+cu132`, `torchvision==0.29.1+cu132`, `triton==3.8.0`, `transformers==5.23.0`, `nvidia-cutlass-dsl==4.8.1`, `nvidia-cublas==13.11.0.59`, `apache-tvm-ffi==0.1.16`, `cuda-python==13.3.1`, `cuda-bindings==13.3.1`, `rich==15.0.0`, `safetensors==0.8.0`.

## 4. Clone and Verify the Three Snapshot Branches

```sh
set -euo pipefail
export WORK=/path/to/dp4ep4-c1024-work
export BRANCH=dp4-ep4-c1024-20261212
mkdir -p "$WORK/bin"

git clone --branch "$BRANCH" --single-branch https://github.com/fernandaspets/hyperflare-inference.git "$WORK/rt"
git clone --branch "$BRANCH" --single-branch https://github.com/fernandaspets/hyperflare-recipes.git "$WORK/recipes"
git clone --branch "$BRANCH" --single-branch https://github.com/fernandaspets/flashinfer.git "$WORK/fi"

# Verify pinned commits and trees:
#   rt HEAD~2 = exact exporter commit
#   rt HEAD~1 = exact serving runtime commit
#   rt HEAD   = test-tools-only CPU predictor update (5 trace_sim/scripts files)
#   recipes HEAD~1 = code commit; recipes HEAD adds only this runbook
test "$(git -C "$WORK/rt" rev-parse 'HEAD~2')" = "2d00b14288144f5677c3250a09fd429831c2db8f"
test "$(git -C "$WORK/rt" rev-parse 'HEAD~2^{tree}')" = "e91af88a825c3853bd3b583fab3de2e8a5baa2bd"
test "$(git -C "$WORK/rt" rev-parse 'HEAD~1')" = "abcf70008d88990d62a320797c52abaa154c6146"
test "$(git -C "$WORK/rt" rev-parse 'HEAD~1^{tree}')" = "3527d8d685938ef962419fd01299041a3fe6fa3c"
test "$(git -C "$WORK/rt" rev-parse HEAD)" = "ac8e97f631bbdc20850896012f79a8963bd96e17"
test "$(git -C "$WORK/rt" rev-parse 'HEAD^{tree}')" = "333fa175f78b814ff6a47f66901242a862ee6e8d"
test "$(git -C "$WORK/rt" diff --name-only 'HEAD~1..HEAD' | tr '\n' ' ')" = "helios/src/server/trace_sim/engine.rs helios/src/server/trace_sim/metrics.rs helios/src/server/trace_sim/mod.rs helios/src/server/trace_sim/timing.rs scripts/dp_ep_predict_rung.py "
test "$(git -C "$WORK/recipes" rev-parse 'HEAD~1')" = "7ae968bbe5ade4892e3f2a7c9e63a8915d427465"
test "$(git -C "$WORK/recipes" rev-parse 'HEAD~1^{tree}')" = "12fe7a3fcb00ca63323e523e9dad73f9c99407c3"
test "$(git -C "$WORK/recipes" diff --name-only 'HEAD~1..HEAD')" = "docs/dp4-ep4-c1024-runbook.md"
test "$(git -C "$WORK/fi" rev-parse HEAD)" = "953336040f2aa637f4012191713d2f418bb95fd1"
test "$(git -C "$WORK/fi" rev-parse 'HEAD^{tree}')" = "a2a143069769e0f70a52bf1402784ca48360c35c"
echo "All three C1024 snapshot checkouts verified."
```

*(Append `--depth 5` to each `git clone` if you want minimal history while keeping `HEAD~2` and the upstream merge-base intact across all three repositories.)*

## 5. Build the Python Environment, `flare_heliopause`, and Native `flare`

Use a **fresh** Python `3.12` virtual environment. If OpenSSL or `liburing` headers/libraries live outside `/usr`, export `OPENSSL_DIR`, `OPENSSL_LIB_DIR`, `OPENSSL_INCLUDE_DIR`, `PKG_CONFIG_PATH`, and `LD_LIBRARY_PATH` first.

```sh
set -euo pipefail
export V="$WORK/venv"
export BRANCH=dp4-ep4-c1024-20261212

# 1. Populate the locked base environment from hyperflare-inference/uv.lock
UV_PROJECT_ENVIRONMENT="$V" uv sync --locked --python 3.12 --project "$WORK/rt" --extra prepare

# 2. Check out the exact verified C1024 exporter tree (HEAD~2) to install ignition and flare_heliopause
git -C "$WORK/rt" checkout --detach 2d00b14288144f5677c3250a09fd429831c2db8f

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

# 5. Check out the exact verified C1024 serving tree (HEAD~1) and build native flare.
#    (HEAD only adds test-tools-gated trace_sim/scripts files; default flare-cli builds are identical.
#    Keep HEAD~2 checked out while running Step 6 if reproducing the exporter commit literally;
#    ignition/ and heliopause/ are byte-for-byte identical across HEAD~2, HEAD~1, and HEAD.)
git -C "$WORK/rt" checkout --detach abcf70008d88990d62a320797c52abaa154c6146
CARGO_TARGET_DIR="$WORK/rt/target" cargo build --locked --release --manifest-path "$WORK/rt/flare-cli/Cargo.toml"
cp "$WORK/rt/target/release/flare" "$WORK/bin/flare"
export F="$WORK/bin/flare"
sha256sum "$F"

# 6. Return to branch HEAD (also exposes the 450 W + VMM-aliasing dp_ep_trace_sim profiles)
git -C "$WORK/rt" checkout "$BRANCH"
```

*Environment note:* Leave `CUDA_VISIBLE_DEVICES`, `B12X_*`, `FLARE_*`, and `FLASHINFER_*` unset during export. In particular, leave `B12X_DYNAMIC_DETERMINISTIC_OUTPUT`, `B12X_SM120_CONSUMER_PDL`, `B12X_SM120_DSMEM_SPLIT`, and `B12X_TC_GEMV_DSMEM_SPLIT` unset — SM120 PDL and automatic DSMEM cluster sizing already default on in this FlashInfer snapshot, and overriding them alters `b12x` forward-cache keys.

## 6. Configure and Export the Dual-Catalog DP4-EP4 Core (C1024, `256/rank × 4`)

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

Run the export on GPUs `0-3` (add `HF_HUB_OFFLINE=1` once the checkpoint revision is cached inside `$WORK/hub-cache`; if seeding `kernel_cache` from an existing `C512` cache directory, copy it first with `cp --reflink=auto -a <old-kc> "$WORK/kernel-cache"` rather than mutating it in place):

```sh
set -euo pipefail
export CKPT="deepseek-ai/DeepSeek-V4.1-Flash-1017@1bae0e1088993b9b82de08f59de5be5a34e42170"
unset CUDA_VISIBLE_DEVICES

# Verified on 32 host CPU threads with --compile-workers 12 (adjust to match CPU count and RAM).
# Add --reuse-weights only when $WORK/core-cache is seeded from a hard-link copy of an existing
# DeepSeek-V4.1-Flash core for the exact same checkpoint revision, layout (interleaved), CSF encoding,
# and BF16 draft head (for example, the verified v2 C512 core).
"$V/bin/ignition" export \
  "$CKPT" \
  --gpus 0-3 \
  --config "$WORK/flare.toml" \
  --compile-workers 12 \
  --verbose \
  --dp-ep \
  --max-concurrency-per-rank 256 \
  --dp-ep-narrow-max-fleet-concurrency 32 \
  --speculative-schedule split \
  --packed-grammar-mask \
  --mtp-draft-tokens 7 \
  --speculative-token-capacity 2048 \
  --speculative-graph-budget 64 \
  --ep-dispatch-codec mxfp8 \
  --ep-combine-codec mxfp8 \
  --ep-expert-layout interleaved \
  --ep-hetero-recv-tokens 12288 \
  --mla-compute-mode bf16 \
  --packed-prefill \
  --prefill-chunk-size 4096 \
  2>&1 | tee "$WORK/export-c1024.log"
```

### Key Flag Notes & Observed C1024 Export Timings

- **Delta from the `dp4-ep4-dual-catalog-20261211-v2` (`C512`) export command:** `--max-concurrency-per-rank 128 -> 256`, `--speculative-token-capacity 1024 -> 2048` (full `256 × 8` MTP7 without truncation), and `--ep-hetero-recv-tokens 8192 -> 12288`. All other flags (`--ep-dispatch-codec mxfp8`, `--ep-combine-codec mxfp8`, `--ep-expert-layout interleaved`, `--mla-compute-mode bf16`, `--packed-prefill`, `--prefill-chunk-size 4096`, default `expert_scale_compression = "csf"`, default BF16 draft head) are unchanged.
- **Weight reuse (`--reuse-weights`):** Keeping the default BF16 draft head makes the `C1024` core weight-compatible with the `v2` `C512` core (`compatible_for_weight_reuse` checks `dp_ep` + `target_weight` + `draft_weight` scopes). During the verified export, `--reuse-weights` completed in **`2.1 s`**, reusing `100%` of the `82,991,413,832 B` per-rank weight payload and `202,758,032,400 B` shared host Engram payload with zero fresh weight repacking. *(Note: any external pre-export script comparing `export_validate_preparation_manifest` parameter scopes against `flare inspect` output should normalize protobuf enum names such as `PREPARATION_PARAMETER_SCOPE_TARGET_WEIGHT` to lowercase short names `target_weight` before comparing; `ignition export --reuse-weights` itself performs scope comparison natively and fails closed on any real mismatch.)*
- **Cache entry naming (`-c1024`):** Omitting `[publishing]` in `$WORK/flare.toml` generates `development-signing-key.pem` and `development-publisher.json` beside `$WORK/flare.toml` and writes the signed core to `$WORK/core-cache/models/deepseek-ai_2FDeepSeek-V4.1-Flash-1017/gb202-dp4ep4-c1024-<YYYYMMDDHHMM>` (`/` is encoded as `_2F`).
- **Observed C1024 export timings (4× RTX PRO 6000 Blackwell @ `240 W`, `--compile-workers 12`, seeded from the `v2` `C512` kernel cache + `--reuse-weights`):**

| Export Stage | Verified C1024 Build (Warm `C512` Kernel Cache + `--reuse-weights`) | Notes |
|---|---:|---|
| Load weights | `42.0 s` | `78.001 GiB` resident per rank; `188.8 GiB` embedding spans |
| Construct graph catalog (`206/206`) | `411.7 s` | `144` wide + `62` narrow graphs |
| Prepare and tune kernels (`2,342` obligations / `1,236` tunable) | `1,749.2 s` | `1,286` measured, `1,098` cached, `552` restored, `0` rejected, `12` compilations (`moe.decode`: `8`, `attention.mla_compress`: `3`)* |
| Compile model forwards (`44/44`) | `972.6 s` | `12` compiler workers |
| Load and warm compiled forwards (`176/176`) | `830.8 s` | Streamed frozen forwards |
| Warm + prepare serving graphs (`206/206`) | `356.7 s` | `0.6 s` warm + `356.1 s` CUDA graph capture |
| Export native core (`P7`) | `88.5 s` | Includes `2.1 s` weight reuse + `1.7 s` graph serialization + `1.3 s` module capture |
| **Total wall time** | **`4,529.5 s` (`75.5 min`, exit `0`)** | Cold-cache export (without warm `C512` kernel cache) takes ~`3.5+ h` |

  *\*Off-card pre-export cache analysis against the `C512` donor kernel cache forecast `963` cached + `1` full-restore + `272` cold-remeasure tunable obligations (`77.99%` zero-measurement); actual `b12x` tuning counters sum per-op hits (`1,286` measured + `1,098` cached + `552` restored) with the longest single op being `gemm.blockscaled_precision` (`646 s`, `487` measured + `408` restored) and `attention.mla_compress` (`215 s`).*

  Serialized output: **`206`** graphs per rank (`9,242` functions, `5,588` modules, `223.5 MB` serialized graphs, `374.5 MB` compiled modules & globals), `~83.9 GB` published data per rank (`82,991,413,832 B` cached + `~923 MB` fresh), and `202.8 GB` shared host data (`202,758,032,400 B` reused, `0` fresh), `~502 GB` apparent total package size (`186` files including `publisher.json`). *(The verified export artifact has `package_id` `0fea3589a17a116cf60a56c9075b255340ec532734e9f8c01fbf5ae192022573` and `model.safetensors` SHA-256 `3d2e9100f4176707133f426a2fc6d6295496ff7835cf23dc6e26de0e191d936f`; fresh exports will differ due to export timestamp, development signature, and tuned graph payloads. One `kernel argument scan … no active recorded allocation` warning per rank during export is expected and benign.)*

## 7. Inspect the Exported Core

Replace `<YYYYMMDDHHMM>` with the exported directory timestamp:

```sh
set -euo pipefail
export F="$WORK/bin/flare"
export CORE="$WORK/core-cache/models/deepseek-ai_2FDeepSeek-V4.1-Flash-1017/gb202-dp4ep4-c1024-<YYYYMMDDHHMM>"

test -d "$CORE" || { echo "Missing exported core directory: $CORE" >&2; exit 1; }
"$F" inspect --graphs --publisher-keys "$WORK/development-publisher.json" "$CORE" | tee "$WORK/c1024-inspect.txt"
"$F" inspect --json --graphs --publisher-keys "$WORK/development-publisher.json" "$CORE" > "$WORK/c1024-inspect.json"

EXPECTED_PER_RANK=256 "$V/bin/python" - "$WORK/c1024-inspect.json" <<'PY'
import json, os, sys

expected_per_rank = int(os.environ["EXPECTED_PER_RANK"])
with open(sys.argv[1], encoding="utf-8") as fh:
    doc = json.load(fh)

par = doc["model"]["parallelism"]
assert par["mode"] == "dp_ep", par
assert par["world_size"] == 4, par
assert par["ep_max_local_tokens"] == 4096, par
assert par["ep_hetero_recv_tokens"] == 12288, par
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
assert len(graphs) == 206, len(graphs)
assert len(wide_graphs) == 144 and len(narrow_graphs) == 62, (len(wide_graphs), len(narrow_graphs))

assert any(g == "packed-proposal256x8-drafts7" for g in wide_graphs), "missing 256x8 wide proposal graph"
assert any(g.startswith("packed-verify") for g in wide_graphs), "missing wide packed-verify graphs"
assert any(g.startswith("narrow-packed-proposal") for g in narrow_graphs), "missing narrow packed-proposal graphs"
assert any(g.startswith("narrow-packed-verify") for g in narrow_graphs), "missing narrow packed-verify graphs"

split = (doc.get("speculation") or {}).get("split") or {}
assert split.get("schedule") == "split", split
assert split.get("packed_grammar_width") == 8, split

fp = doc["core"]["publisher"]["fingerprint"]
assert len(fp) == 64 and all(c in "0123456789abcdef" for c in fp.lower()), fp
print(
    f"inspect OK: DP4-EP4 fleet={per_rank * 4} ({per_rank}/rank) narrow<=32 hetero=12288 "
    f"total={len(graphs)} wide={len(wide_graphs)} narrow={len(narrow_graphs)} fp={fp}"
)
PY
```

## 8. Serve with Native `flare run`

Ensure `ulimit -n` is at least **`16384`** on both server and client shells when serving up to `1,024` concurrent streaming connections. Observed cold-process startup (with weights in page cache) on the reference host with `abcf7000` is **`51.7 s`** (`C=1` smoke gate).

```sh
set -euo pipefail
ulimit -n 16384
unset CUDA_VISIBLE_DEVICES
export DEV_KEY_FINGERPRINT="$(jq -r '.core.publisher.fingerprint' "$WORK/c1024-inspect.json")"

"$F" run "$CORE/model.safetensors" \
  --publisher-keys "$WORK/development-publisher.json" \
  --dangerously-approve-key "$DEV_KEY_FINGERPRINT" \
  --dangerously-accept-publisher local-development \
  --gpus 0,1,2,3 \
  --host 127.0.0.1 \
  --port 8011 \
  2>&1 | tee "$WORK/flare-c1024-run.log"
```

- `flare run` defaults to the core's exported per-rank concurrency (`256/rank` = `1,024` fleet slots). Pass `--max-concurrency-per-rank <N>` to cap lower; bare `--max-concurrency` is rejected on DP-EP cores.
- Expected ready line:
  `http://127.0.0.1:8011 · 131072 tokens/request · DP4-EP4 (hetero recv 12,288, narrow<=32 fleet) · 1024 fleet slots (256/rank) · 4 independent KV pools`

### Quick Smoke Check (`C = 1` Prefill Buckets + Narrow → Wide → Narrow)

In a second terminal against the running server (on the verified `abcf7000` C1024 smoke boot, `3/3` sequential `C = 1` prompts of `136`, `436`, and `2,037` prompt tokens returned `32` completion tokens each with prefill advancing `0 → 136 → 572 → 2,609` and clean `flare exit 0`):

```python
import concurrent.futures, json, os, urllib.request

BASE = "http://127.0.0.1:8011"
EXPECTED_PER_RANK = int(os.environ.get("EXPECTED_PER_RANK", "256"))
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

## 9. Measured Benchmarks & 450 W Projections (Hyperflare Only)

All measured rows below were collected on the [Section 2](#2-reference-hardware--os-setup) host (4× RTX PRO 6000 Blackwell Workstation Edition, PCIe Gen4 x16, **+250 MHz core / +6000 MHz memory** offsets, driver `615.71.09`, 2× EPYC 72F3, 512 GB DDR4-3200 ECC) using the multi-turn tool-calling real-trace replay harness (`90 s` steady-state measurement window after `2` warm turns per concurrency slot, replicated across slots, seed `0`, strict response validation, fresh `flare` boot per rung). Measured rows ran at **240 W** per card except the explicitly labeled **450 W** C512 reference run in [Section 9.3](#93-measured-c512-reference-240-w-vs-450-w-v2-c512-core). All **450 W C1024 numbers** in [Section 9.4](#94-modeled-450-w-projections-cpu-simulator--not-gpu-measurements) are **CPU-modeled projections**, not GPU measurements.

### 9.1 Measured C1024 Real-Trace Replay Rung (`240 W`, `abcf7000`)

Measured on a fresh boot of native `flare` compiled from **`abcf70008d88990d62a320797c52abaa154c6146`** serving the verified `C1024` (`256/rank`, `narrow<=32`, `d=7`, `cap=2048`, `hetero=12288`) core at **240 W** (`90 s` steady-state measurement window after `9,440` warm turns = `2` warm turns per slot, replicated across `1,024` slots, seed `0`, strict response validation). Completed with benchmark exit `0`, **`0` failed turns** (`flare_requests_failed_total = 0`), **`0` length cuts**, **`3,791 / 3,791` schema-valid tool calls** (`0` schema-invalid), and clean `flare exit 0` — but hit a **KV-cache / prefix-thrashing cliff** (`0.78%` KV pages free at window open):

| Metric (Real-Trace Replay, `240 W`) | Measured **`C1024`** (`abcf7000`, C1024 Core) | Measured **`C512`** Reference (`ddd1ae1f`, `v2` C512 Core) | Δ (`C1024` vs. `C512`) |
|---|---:|---:|---:|
| Window Output (`tok/s`) | **`2,694.0`** *(KV-thrashing cliff)* | `8,182.0` | `0.329×` (`−67.1%`) |
| Output Tokens in Window (`s`) | `241,949` (`89.8 s`) | `735,630` (`89.9 s`) | `−67.1%` |
| Turns Completed (`90 s`, failed) | `1,461` (`0` failed; `1,022` late) | `2,754` (`0` failed; `495` late) | `−47.0%` |
| TTFT p50 / p95 (`ms`) | **`8,011.6 / 51,961.0`** | `192.3 / 612.6` | `41.7×` / `84.8×` |
| E2E p50 / p95 (`ms`) | `22,574 / 67,608` | `8,539 / 32,995` | `2.64×` / `2.05×` |
| Lane Decode p50 (`tok/s`) | `10.59` | `17.84` | `−40.6%` |
| Fleet KV Pool Capacity (pages / GPU) | **`369,548`** (`92,387`/GPU, `10.54 GiB`/GPU) | `453,744` (`113,436`/GPU, `12.41 GiB`/GPU) | **`−18.6%`** (`−84,196` pages) |
| KV Free at Window Open | **`0.78%`** (`2,883` pages free) | `23.3%` (`105,543` pages free) | **`−22.5 pp`** |
| Cached Prefix Share (`%`) | **`97.726%`** | `99.990%` | `−2.264 pp` |
| Uncached Prompt Tokens in Window | **`610,272`** | `5,761` | **`105.9×`** |
| Warm-Up Pass (`turns` / `wall s`) | `9,440` turns / `2,014.4 s` | `4,720` turns / `1,161.0 s` | `2.0×` turns / `1.73×` wall |
| Schema-Valid Tool Calls / Length Cuts | `3,791 / 3,791` (`0` invalid) / `0` cuts | `4,338 / 4,339` (`1` invalid) / `0` cuts | Clean |

- **Boot KV allocation (`flare run` log):** `Plan cache. per GPU 10.54 GiB cache budget · 92387 KV pages`; `Allocate cache. 42.1 GiB · 11825536 KV tokens · limited by memory`.
- **Root cause of the `C1024` throughput cliff:** Expanding the core to `256` lanes/rank with `--speculative-token-capacity 2048`, `--ep-hetero-recv-tokens 12288`, and both Narrow (`<= 32`) and Wide (`d = 7`) catalogs consumes additional VRAM for live state, `SplitProposalStorage`, IPC slabs, and `206` captured graphs, shrinking the fleet KV pool by **`84,196` pages (`−18.6%`)** relative to `C512` (`453,744 -> 369,548`). With `1,024` active multi-turn sessions plus Flare's VMM-aliased snapshot-backing pages (`~33` KV pages per retained checkpoint), the working set exceeds `369,548` pages: the pool opened the measurement window at **`0.78%` free** (`2,883` pages), prefix cache hit rate dropped from `99.990%` to `97.726%`, uncached prompt recomputation spiked **`106×`** (`5,761 -> 610,272` tokens), and TTFT p50 jumped from `192.3 ms` to `8,011.6 ms`, dragging steady-state output down to **`2,694.0 tok/s`**.
- **Scope note:** Both the core (`C1024` vs. `v2` `C512`) and the serving binary (`abcf7000` vs. `ddd1ae1f`) differ between the two columns above. The runtime remained completely stable throughout (`0` failed turns, `0` CUDA event-duration errors, `3,791/3,791` valid tool calls, `flare exit 0`).

### 9.2 Measured Narrow `C1–C32` Real-Trace Replay After Trailing-Anchor Fix (`240 W`)

Measured on the verified `v2` `C512` core at **240 W** after landing the Narrow prefill-first, Narrow in-flight prefix coalescing, and Decode `promote_request_anchor` trailing-anchor fixes (all included in `abcf7000`, `0` failed turns, `0` length cuts, `0` schema-invalid tool calls, `0` CUDA event-duration errors, clean `flare exit 0` across all 4 boots). Compared against the `dp4-ep4-dual-catalog-20261211-v2` (`ddd1ae1f`) baseline on the same core and recipe:

| Concurrency (`C`) | Window Output (tok/s) | Δ vs. `v2` (`ddd1ae1f`) | Turns Completed (`90 s`) | TTFT p50 / p95 (ms) | E2E p50 / p95 (ms) | Lane Decode p50 (tok/s) | KV Free at Window | Cached Prefix | Warm Wall (s) | Cold First Turns | Endpoint Captures (`role="endpoint"`) |
|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| `1` | **`427.0`** | `+4.3%` *(vs. `409.5`)* | `67` *(+1 late)* | `81.3 / 265.3` | `559.5 / 3,791.8` | `467.77` | `99.8%` | `94.4%` | `2.0` | `1` | `12` *(down from `240`)* |
| `8` | **`909.8`** | **`+19.0%`** *(vs. `764.7`)* | `157` *(+8 late)* | `117.9 / 362.6` | `1,961.2 / 18,406.0` | `128.25` | `98.8%` | `94.9%` | `6.8` | `3` | `8` *(down from `548`)* |
| `16` | **`1,129.9`** | **`+20.6%`** *(vs. `937.0`)* | `225` *(+13 late)* | `126.2 / 343.4` | `2,789.8 / 24,169.3` | `76.60` | `97.8%` | `95.6%` | `14.5` | `3` | `48` *(down from `716`)* |
| `32` | **`1,414.8`** | `+4.2%` *(vs. `1,358.3`)* | `317` *(+29 late)* | `146.1 / 360.6` | `3,884.5 / 24,361.1` | `49.29` | `96.5%` | `96.0%` | `18.3` | `3` | `32` *(down from `992`)* |

- **Mechanisms verified on silicon:** Lockstep Narrow coalescing cut cold first turns from `8 / 16 / 32` to `3 / 3 / 3` and slashed warm-up wall times (`C32`: `52.6 s -> 18.3 s`); Narrow prefill-first cut TTFT p50/p95 (`C32`: `345.1 / 1,981.2 ms -> 146.1 / 360.6 ms`); and stopping Decode `promote_request_anchor` from promoting probed `Endpoint` checkpoints suppressed `93–99%` of redundant endpoint captures (`work_budget` skips `208 / 504 / 700 / 952`, anchor reservations `0`).
- *(Baseline note: the full 9-rung `C1–C512` real-trace ladder, `C1–C512 × 0–128k` synthetic sweep, and unmodified `lil-bench --profile standard` run on `ddd1ae1f` are recorded in the `dp4-ep4-dual-catalog-20261211-v2` runbook.)*

### 9.3 Measured C512 Reference: `240 W` vs. `450 W` (`v2` C512 Core)

Measured on the verified `v2` `C512` core with the `ddd1ae1f` binary using the identical seeded real-trace replay recipe (`90 s` steady-state window after `4,720` warm turns, fresh boot, `0` failed turns, `flare exit 0`). **Do not mix the `450 W` row into `240 W` tables** — it is included here as the measured power-scaling reference and calibration anchor for the `450 W` projections below:

| Metric (`C512`, `v2` C512 Core) | Measured **`240 W`** | Measured **`450 W`** *(reference)* | Δ (`450 W` vs. `240 W`) |
|---|---:|---:|---:|
| Window Output (`tok/s`) | `8,182.0` | **`13,596.5`** | **`+66.2%`** |
| Turns Completed (`90 s`, failed) | `2,754` (`0` failed; +`495` late) | **`4,082`** (`0` failed; +`483` late) | `+48.2%` |
| TTFT p50 / p95 (`ms`) | `192.3 / 612.6` | **`118.0 / 367.6`** | `−38.6%` / `−40.0%` |
| E2E p50 / p95 (`ms`) | `8,538.5 / 32,994.7` | **`5,207.8 / 26,513.1`** | `−39.0%` / `−19.6%` |
| Lane Decode p50 (`tok/s`) | `17.84` | **`29.32`** | `+64.3%` |
| Warm Pass Wall (`4,720` turns, `s`) | `1,161.0` | **`709.1`** | `−38.9%` |
| KV Free at Window Open (`453,744` fleet pages) | `23.3%` (`105,543` free) | `31.7%` (`143,817` free) | — |
| Cached Prefix (`%`) | `99.99%` | `99.997%` | — |
| Schema-Invalid / Length Cuts | `1 / 0` | `0 / 2` | — |

- **`450 W` window telemetry (`nvidia-smi`, `0.5 s` polling, `n = 179` samples/card):** cards sat against the `450 W` limit for `90.5–97.2%` of the window (`sw_power_cap` active; mean draw `447.3–447.4 W`/card, `1,789.4 W` sum; peak instant `480.2–509.3 W`), mean SM clock **`2,568 MHz`** (`2,420–2,672 MHz` per-card means, `2,295–3,090 MHz` range), mean GPU util `94.7%`, max GPU temperatures `77–89 °C`. Lane decode speed rose `+64.3%` alongside `+66.2%` aggregate throughput on the same seeded trace mix, confirming clock/power headroom rather than workload drift.

### 9.4 Modeled `450 W` Projections (CPU Simulator — Not GPU Measurements)

> **PROJECTION NOTICE:** Every `C1024` `450 W` figure (and every row marked **`[PROJECTION]`**) in this subsection is a **modeled CPU projection** from `dp_ep_trace_sim` (`ac8e97f6`), **not** a live `450 W` GPU measurement.

#### How `dp_ep_trace_sim` Is Built and Calibrated

`dp_ep_trace_sim` (compiled from `ac8e97f6` with `--features runtime-core,server,test-tools`) executes Helios's real `RequestScheduler`, `DpRouter`, `decide_dp_ep_wave`, `SplitDepthController`, and `DpEpSplitWorldController` on CPU against the same 82-trace replicated multi-turn pool (`--seconds 90 --warm-full-pool`). Its per-graph timing model (`helios/src/server/trace_sim/timing.rs`) is calibrated from Prometheus `/metrics` captures of the measured `v2` `C512` `240 W` and `450 W` runs (`0.577×` compute-time scaling factor at `450 W` relative to `240 W`), with `--snapshot-alias-pages 33` modeling Flare's VMM `share_snapshot_pages` backing (`~33` KV pages aliased per retained shared snapshot slot, matching `113,436 / 3,435` on the `C512` VMM pool).

#### Calibration Anchors vs. Measured Silicon (Raw Simulator Runs `≈ 4.4–5.8%` Low)

| Calibration Anchor (`v2` C512 Core) | Power | Raw `dp_ep_trace_sim` `[MODELED]` (tok/s) | Measured GPU (tok/s) | Raw Sim vs. Measured | Sim TTFT p50 vs. Measured (ms) | Sim KV Free (VMM-Aliased `33` pg/snap) |
|---|---:|---:|---:|---:|---|---:|
| `C128` (`dsv41-export1f-240w`) | `240 W` | `4,511.8` | `4,717.2` | `−4.4%` | — | — |
| `C256` (`dsv41-export1f-240w`) | `240 W` | `6,240.3` | `6,532.0` | `−4.5%` | — | — |
| `C512` (`dsv41-export1f-240w`) | `240 W` | `7,803.0` | `8,182.0` | `−4.6%` | `158.9` vs. `192.3` | `55.8%` (`137,775` snap-backing, `0` evict) |
| `C512` (`dsv41-export1f-450w`) | `450 W` | `12,813.3` | `13,596.5` | `−5.8%` | `87.7` vs. `118.0` | `55.3%` (`138,600` snap-backing, `0` evict) |

#### C1024 Projections (`256/rank`, `narrow<=32`, `d=7`, `cap=2048`, `hetero=12288`, `105k` KV Pages/Rank, VMM-Aliased `33` pg/snap)

| Configuration (Status) | Power | Raw Projected Output (tok/s) | Bias-Adjusted Band *(applying C512 `−4.6%` / `−5.8%` offset)* | Projected Turns (`90 s`) | Projected TTFT p50 (ms) | Projected `emit/rd` / Avg Spec Wave | Projected KV Free (VMM-Aliased) | Snapshot Evictions |
|---|---:|---:|---|---:|---:|---|---:|---:|
| `C1024` `dsv41-c1024-240w` **`[PROJECTION]`** | `240 W` | **`8,449.1`** *(raw)* | `~8,850–8,900` *(if `−4.6%` offset holds)* | `2,842` | `273.7` | `3.09` / `326.8 ms` (`93.6%` decode) | **`10.8%`** (`256,476` snap + `118,049` KV) | `0` |
| `C1024` `dsv41-c1024-450w` **`[PROJECTION]`** | **`450 W`** | **`14,541.7`** *(raw)* | **`~15,400`** *(if `−5.8%` offset holds)* | `4,343` | `165.5` | `3.07` / `185.3 ms` (`90.0%` decode) | **`11.1%`** (`256,113` snap + `117,092` KV) | `0` |

- **Projection caveats:**
  1. Both `240 W` and `450 W` C1024 rows assume linear `240 W -> 450 W` (`0.577×`) compute scaling extrapolated from the `C512` `450 W` reference run and `105k` KV pages/rank with `33`-page VMM snapshot aliasing.
  2. With VMM snapshot aliasing enabled, projected KV headroom narrows to **`~10.8–11.1%` free** (`~256k` snapshot-backing + `~117–118k` pure KV pages out of `420k` fleet pages). Any increase in retained checkpoint count or longer live turns at `C1024` can push the VMM pool into eviction and prefill tax — which is why [Section 9.1](#91-measured-c1024-real-trace-replay-rung-240-w-abcf7000) reports live silicon KV behavior directly.
  3. **Direct comparison against measured `C1024` silicon ([Section 9.1](#91-measured-c1024-real-trace-replay-rung-240-w-abcf7000)):** `dp_ep_trace_sim`'s built-in `dsv41-c1024-{240w,450w}` profiles assumed **`105,000` KV pages/rank (`420,000` fleet pages)**, leaving `10.8–11.1%` free (`~45.5k` pages headroom above the `~374.5k`-page KV + VMM-snapshot-backing working set) and `0` evictions — projecting **`8,449.1 tok/s` (`240 W`)** and **`14,541.7 tok/s` (`450 W`)**. The actual exported `C1024` (`narrow<=32, d=7`) core only achieved **`92,387` KV pages/rank (`369,548` fleet pages)** on 4× 96 GB GPUs — **`50,452` fewer fleet pages** than the simulator assumed, placing the real pool **below** the `~374.5k`-page threshold (`0.78%` free, `610,272` uncached tokens recomputed, **`2,694.0 tok/s`** measured at `240 W`). Consequently, the **`14,541.7 tok/s` (`~15.4k` bias-adjusted) `450 W` projection** represents the **un-thrashed, non-KV-bound envelope** achievable only once the `C1024` KV/snapshot working set fits inside available VRAM (for example, by lowering VMM snapshot-backing retention, dropping the Narrow catalog (`narrow=0`), or trimming draft depth `d=7 -> d=3` to reclaim VRAM back into KV pages).

#### Reproducing the CPU Projections Locally (No GPUs Required)

From `$WORK/rt` checked out at branch `HEAD` (`ac8e97f6`, using `--synthetic` when the private trace corpus is not present; supply `--traces-dir <dir> --replicate` to run against your own gzipped multi-turn traces):

```sh
set -euo pipefail
git -C "$WORK/rt" checkout dp4-ep4-c1024-20261212
CARGO_TARGET_DIR="$WORK/rt/target" cargo build --locked --release \
  --manifest-path "$WORK/rt/helios/Cargo.toml" \
  --features runtime-core,server,test-tools \
  --bin dp_ep_trace_sim

# Synthetic reproducible projection check at C1024 (240 W and 450 W, VMM snapshot aliasing = 33)
python3 "$WORK/rt/scripts/dp_ep_predict_rung.py" \
  --sim-bin "$WORK/rt/target/release/dp_ep_trace_sim" \
  --synthetic --concurrency 1024 --seconds 90 --warm-full-pool \
  --hardware-profile dsv41-c1024-240w --snapshot-alias-pages 33

python3 "$WORK/rt/scripts/dp_ep_predict_rung.py" \
  --sim-bin "$WORK/rt/target/release/dp_ep_trace_sim" \
  --synthetic --concurrency 1024 --seconds 90 --warm-full-pool \
  --hardware-profile dsv41-c1024-450w --snapshot-alias-pages 33
```

## 10. Known Issues, Resolved Caveats & Upstream Alignment

- **Resolved since `dp4-ep4-dual-catalog-20261211-v2` — `invalid speculative CUDA event duration` worker exit:** Fixed in `abcf7000` (`helios/src/cuda.rs`, `helios/src/execution/transport.rs`). `Event::elapsed_ns` now returns `Ok(None)` on non-finite, `<= 0.0`, sub-nanosecond, or overflowing `cuEventElapsedTime` samples, and `GraphExecutor::poll` records the omission without poisoning the worker while continuing to poison on CUDA driver errors.
- **High-concurrency host and VMM sizing at `C1024`:**
  - Set `ulimit -n 16384` (or higher) on both server and client processes to avoid file-descriptor exhaustion across `1,024` concurrent streaming connections.
  - Note that `tokio::net::TcpListener::bind` on the pinned `tokio 1.53.1` / `mio 1.2.3` stack defaults to a kernel listen backlog of `128`; wave-paced client connection bursts (or raising OS/listener backlog in future builds) avoid SYN drops when opening `1,024` simultaneous connections.
  - **KV-cache / VMM snapshot-backing cliff at `C1024` (`narrow<=32`, `d=7`):** On 4× 96 GB GPUs, this first `C1024` core yields `92,387` KV pages/GPU (`369,548` fleet, `42.1 GiB`, `−18.6%` vs. `C512`'s `453,744`), which is below the combined `1,024`-session KV + VMM-aliased snapshot-backing working set (`~374.5k` pages in `dp_ep_trace_sim`). As a result, real-trace `C1024` thrashes the prefix cache (`0.78%` free, `610,272` uncached tokens recomputed, `2,694.0 tok/s` at `240 W`) despite `0` failed turns and `3,791/3,791` valid tool calls. Avoiding this cliff at `C1024+` requires either reclaiming VRAM into KV pages (e.g., `narrow=0` and/or shorter speculative draft depth `d=3` instead of `d=7`) or reducing VMM snapshot-backing page retention in `PrefixCheckpointCache`. For non-KV-bound `240 W` multi-turn throughput on 4× 96 GB GPUs today, use `C512` (`8,182.0 tok/s` at `240 W`, `13,596.5 tok/s` at `450 W`).
- **Minor non-functional differences on the published snapshot branches vs. the exact build checkouts:**
  - `hyperflare-inference` `2d00b142` (`e91af88a825c3853bd3b583fab3de2e8a5baa2bd`), `abcf7000` (`3527d8d685938ef962419fd01299041a3fe6fa3c`), and `ac8e97f6` (`333fa175f78b814ff6a47f66901242a862ee6e8d`) are byte-for-byte identical to the exporter, serving, and `test-tools` simulator trees run on the host.
  - `hyperflare-recipes` `7ae968bb` (`12fe7a3fcb00ca63323e523e9dad73f9c99407c3`) omits only two offline private-archive replay helpers; all recipes, components, qualification utilities (including `qualify/deepseek41_dp_ep.py`), docs, and recipe/component tests are byte-for-byte identical.
  - `flashinfer` `95333604` (`a2a143069769e0f70a52bf1402784ca48360c35c`) strips internal reference tags from comments/docstrings in five Python files only (AST-identical across all three modified production modules; docstring-only edits in two tests). All runtime semantics are unchanged; only source-text hashes change if reusing a forward cache created from unstripped source files.
- **Snapshot status & upstream alignment:** Each `fernandaspets/*` fork retains `main` as its default branch. These un-rebased snapshot branches (`dp4-ep4-c1024-20261212` and `dp4-ep4-dual-catalog-20261211-v2`) are published strictly for end-to-end reproducibility and are not intended to be merged verbatim. For standalone reviewable changes, follow the open PRs authored by `fernandaspets` on `NVIDIA/hyperflare-inference` (`#857`, `#891`, `#892`, `#901`, `#902`, `#913`–`#917`, `#936`–`#939`), `local-inference-lab/hyperflare-recipes` (`#257`, `#265`, `#266`), and `local-inference-lab/flashinfer` (`#275`, `#306`, `#307`).
