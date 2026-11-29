## Summary

<!-- What changes, and why? One or two paragraphs. -->

## Scope

<!-- What is intentionally included and what is out of scope. Name the files/modules. -->

## How it was tested

<!-- Say what you actually ran; do not paste whole logs. -->

- [ ] `BB_LTO=OFF BB_PGO=off bash build.sh --test`
- [ ] A game/profile run; name the scene, save and settings:
- [ ] Rendering comparison (same frame, before/after), if the change affects output:
- [ ] New test added or updated, if the change needs one:

## Performance (only for changes that can affect frame time)

<!-- Include: hardware, driver, resolution, upscaler, cap, BB_* flags, scene, number of pairs,
     median and min-max, spread, and stage A/B busy numbers. Remove private paths and names. -->

- Baseline:
- After:
- Result and conclusion:

## Checklist

- [ ] The commits are focused, and each has a `Signed-off-by` DCO line.
- [ ] New source files carry the SPDX header; reused code keeps its original notice.
- [ ] New behavior is behind a `BB_*` switch (off by default unless an A/B justifies it).
- [ ] An environment variable is documented in the owning repository
      (`bine-ps4/gpu/shim/bb_env_vars.def` and its generated `docs/ENVIRONMENT.md`,
      `python3 bine-ps4/scripts/env_vars.py --doc`).
- [ ] No game data, keys, saves, generated build outputs/caches or personal paths are included.
- [ ] Relevant docs are updated (for example `docs/STATUS_AND_CAPABILITIES.md` when test
      coverage changes, and the test list in `build.sh --test`).

## Related issues

<!-- Fixes #... -->
