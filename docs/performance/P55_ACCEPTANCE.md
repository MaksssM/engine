# P5.5 — Final Acceptance Record

Date: 2026-12-24. Branch: `feature/p55-gpu-instancing`.
Base HEAD: `f8493856cb11aacfb14313b64f33027e14a53837`.
This document is the permanent record of P5.5 completion and acceptance.

## 1. Final verdict

`P5.5 ACCEPTED WITH LIMITATIONS`

Core GPU instancing for color and shadow is implemented, enabled in production,
and validated with GPU-backed tests and benchmarks. The limitations listed in
section 6 are accepted and remain open.

## 2. Completed phases

- P5.5.0 — Benchmark & Contract
- P5.5.1 — CPU Batch Construction
- P5.5.2 — Production Color Instancing
- P5.5.3 — Main Surface and Viewport Validation
- P5.5.4 — Production Shadow Instancing
- P5.5.5 — Performance Optimization
- P5.5.6 — Final Acceptance

## 3. Main achievements

- Production GPU instancing for Opaque and Alpha Mask materials.
- Production shadow instancing for Plain and Alpha shadow pipelines.
- Main Surface and Viewport integration.
- Dedicated reusable instance buffers (chunked, geometric growth, no
  per-entity GPU allocation).
- Deterministic batching (first-appearance batch order, input order inside a
  batch).
- Exactly-once fallback: unsupported or failed batches fall back to individual
  draws, never both instanced and individual for the same instance.
- Preserved individual rendering paths.
- GPU-backed validation on NVIDIA RTX 5060 Ti / Vulkan.

## 4. Performance results

Confirmed values from the P5.5.5 benchmarks (NVIDIA RTX 5060 Ti, Vulkan,
release build, 640x480, quality preset High, MSAA 1, 900 measured frames per
scenario; reference `chunk_boundary` has 30 frames):

- 10000.shared: 5.529 ms production vs 60.205 ms individual reference CPU p50.
- CPU submission improvement: 10.89x.
- Color draw calls: 10000 -> 1.
- Shadow draw calls: 10000 -> 1.
- 65537 instances: 2 chunk draws per pass (one batch, two chunk buffers).
- Peak instance-buffer capacity: 18.87 MB (18874368 bytes, one buffer; color
  and shadow capacities are equal in these runs).

CPU submission time is not equal to total frame time or FPS. It measures only
CPU-side frame preparation and submission; it excludes GPU execution, present,
and vsync. The 10000.shared values above are offscreen Viewport measurements
with forced shadow refresh. On the Main Surface at 10000.shared, production
CPU p50 is 4.542 ms vs 61.296 ms reference, and that surface CPU time is
mostly vsync-bound for small scenarios.

## 5. Verification

Final verification results:

- 683 unit tests passed.
- 3 startup tests passed.
- 0 failed.
- `cargo fmt`: PASS.
- `scripts/verify.ps1`: PASS.
- `cargo build --release`: PASS.
- `git diff --check`: PASS.
- GPU-backed tests executed on RTX 5060 Ti / Vulkan.

## 6. Known limitations

- Shadow cache invalidation has CPU state-machine coverage, but no
  renderer-level GPU readback.
- `BatchKey` uses the 64-bit high part of `AssetId` (`Handle::id()`); a
  theoretical collision risk exists for distinct assets with the same high 64
  bits.
- Blend transparency has no full back-to-front sorting.
- Blend shadow caster remains solid (Plain shadow caster pipeline).
- Instance buffers do not shrink automatically after large workloads.
- Light-space per-caster culling is not implemented. The current light
  projection is fitted to the bounds of all casters, so a conservative
  rejection test would reject no valid caster.
- The Editor has no separate controls for `cast_shadows` and
  `receive_shadows`.
- The reference `chunk_boundary` measurement is limited to 30 frames (5
  warm-up, 30 measured, 1 repetition); the production run uses the full
  methodology.

## 7. References

- [P55_INSTANCING_CONTRACT.md](P55_INSTANCING_CONTRACT.md) — frozen ABI and
  batch contract, phase amendments P5.5.1–P5.5.5.
- [P555_PERFORMANCE_REPORT.md](P555_PERFORMANCE_REPORT.md) — P5.5.5
  performance and validation report, including P5.5.6 smoke notes.
- Historical baseline JSON files (unchanged):
  - [baselines/p5.5.0-pre-instancing.json](baselines/p5.5.0-pre-instancing.json)
  - [baselines/p5.5.0-pre-instancing-correction.json](baselines/p5.5.0-pre-instancing-correction.json)
  - [baselines/p5.5.2-post-instancing.json](baselines/p5.5.2-post-instancing.json)
  - [baselines/p5.5.3-main-surface-validation.json](baselines/p5.5.3-main-surface-validation.json)
  - [baselines/p5.5.3-viewport-validation.json](baselines/p5.5.3-viewport-validation.json)
  - [baselines/p5.5.4-shadow-post-instancing.json](baselines/p5.5.4-shadow-post-instancing.json)
- P5.5.5 baseline JSON files:
  - [baselines/p5.5.5-viewport-production-forced-shadow.json](baselines/p5.5.5-viewport-production-forced-shadow.json)
  - [baselines/p5.5.5-viewport-reference-individual-forced-shadow.json](baselines/p5.5.5-viewport-reference-individual-forced-shadow.json)
  - [baselines/p5.5.5-viewport-production-steady.json](baselines/p5.5.5-viewport-production-steady.json)
  - [baselines/p5.5.5-surface-production-forced-shadow.json](baselines/p5.5.5-surface-production-forced-shadow.json)
  - [baselines/p5.5.5-surface-reference-individual-forced-shadow.json](baselines/p5.5.5-surface-reference-individual-forced-shadow.json)
