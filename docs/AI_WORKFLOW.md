# AI-Assisted Development Workflow (`bine`)

> **Russian version:** [AI_WORKFLOW.ru.md](AI_WORKFLOW.ru.md)

`bine` is developed through a transparent **human-led, multi-model AI-assisted engineering workflow**. Every architectural decision, performance target, hardware test, and merge is owned by the human author, while multiple AI models act as isolated coding, review, and analysis workers.

---

## 1. Division of Responsibilities

### Human Architect & Author (`deadinside28`)
- **Architecture & Priorities:** Defines the 3-repository boundary (`bine` / `bine-ps4` / `bine-sdk`), optimization targets (e.g., D1 direct execution, `v2` shader translator, Steam Deck 15 W budget), and release milestones.
- **Hardware Testing & Acceptance:** Runs real-hardware verification and phase-matched A/B benchmarks on PC and Steam Deck, inspects visual output, and accepts or rejects patches.
- **Integration & Licensing:** Owns final merges into integration branches, provenance audits, and repository licensing (`LGPL-3.0-or-later` + §7(b)/§7(e) + Mod Exception for `bine`, `GPL-3.0-or-later` for `bine-ps4`, `0BSD` for `bine-sdk`).

### AI Models (Current: Google AI Ultra / `Gemini 4` primary; Historical: `DeepSeek`, `Claude`, `OpenAI Codex`)
- **Current Daily Stack (December 2026):** Development runs primarily on **Google AI Ultra** (the `Gemini 4` model family via Antigravity) for architecture orchestration, isolated implementation, code review, and visual/performance verification, with **DeepSeek** kept as an emergency fallback. **Claude** and **OpenAI Codex** were retired from active daily development in early December 2026 (their historical contributions from earlier phases remain preserved in git history).
- **Isolated Implementation:** Each task runs in a dedicated `git worktree` on a `task/*` branch so parallel efforts never collide or pollute the main tree.
- **Independent Code Review:** Non-trivial patches (memory/synchronization, shader cache keys, command ordering) are reviewed in a fresh context (`bbport-review`) against the diff and invariants before acceptance.
- **Profiling & Root-Cause Analysis:** Models analyze `BB_SECTIONS=1` self-time profiles, `perf`, `DrawCache`/`HostPrep` counters, and SPIR-V instruction/branch counts to propose targeted changes.
- **Automated Verification Gates:** Every change must pass automated checks before merge:
  - `build.sh --test` (unit and integration tests)
  - `BB_V2_READY=verify` / `BB_GAME_VK_DIRECT=verify` (`0` pipeline/register mismatches)
  - `VK_LAYER_KHRONOS_validation` (`0` new VUIDs)
  - `BB_EMULATE_NV_LIMITS=turing` (`subgroup_size=32`, `0` SPIR-V/device errors)
  - `2×180 s` soak stability checks (`0` `GPU_RESET`) and automated visual luma/tile detectors.

---

## 2. Real `git log` Statistics (Translator `v2` Era: `2026-11-03` – `2026-11-26`)

All AI contributions are explicitly recorded in commit trailers (`Co-Authored-By:`). Across the `v2` translator and D1/Ready optimization window (`2026-11-03` through `2026-11-26`, out of `775` total commits in the repository since `2026-10-29`):

- **Total commits in window:** **`752`** (`+332,921 / -181,308` lines)
- **Human-only / merge commits (no `Co-Authored-By:`):** **`11`**
- **Multi-model collaborative commits (≥2 AI families):** **`196`**

| Model Family | Commits (non-exclusive*) | Share of Window | Lines Changed (`+` / `-`) |
|---|---|---|---|
| **Gemini 4** | `365` | `48.5%` | `+123,735 / -71,530` |
| **DeepSeek** | `360` | `47.9%` | `+119,755 / -45,594` |
| **Claude Opus / Sonnet** | `204` | `27.1%` | `+31,747 / -9,530` |
| **OpenAI Codex** | `18` | `2.4%` | `+4,982 / -445` |

*\*Because `196` commits include multiple `Co-Authored-By:` trailers (for example, one model implementing and another reviewing or integrating), the per-family counts sum to more than `752`.*

**Post-`2026-11-26` phase (3-repository split & December 2026 pre-release):** After retiring Claude from the daily workflow, the 3-repository split (`bine` / `bine-ps4` / `bine-sdk`), full GPL precompilation with Fossilize-style driver-cache warming, live upscaler preset switching, and RAM/VRAM optimizations were carried out primarily on **Google AI Ultra (`Gemini 4` / Antigravity)**.

---

## 3. Why Full Git History Is Published (`git filter-repo`, No Squash)

The public repositories are prepared using **`git filter-repo`** rather than squashing commits into a single initial commit:

1. **Full Attribution Transparency:** Every commit preserves its exact author, timestamp, diff, and `Co-Authored-By:` trailers so the contribution of the human architect and each AI model is openly auditable.
2. **Clean Provenance & Boundary Hygiene:** `git filter-repo` removes internal-only scratch files and enforces the 3-repository boundary while keeping the real engineering history (including experiments, rollbacks, and fixes) intact.
3. **Reproducible Engineering Context:** Future contributors can trace why specific design decisions (e.g., `HostPrep v2`, `stamp_bound_mode`, `BB_IMAGE_DCC_RT=1`, or `v2` IR choices) were made and verified.
