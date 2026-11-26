import json
import sys

path = sys.argv[1]
lines = []
with open(path, encoding="utf-8") as catalog:
    for number, line in enumerate(catalog, 1):
        line = line.strip()
        if not line:
            continue
        try:
            lines.append(json.loads(line))
        except Exception as error:  # noqa: BLE001 - a diagnostic checker
            print(f"{path}:{number}: invalid JSON: {error}", file=sys.stderr)
            sys.exit(1)
modules = [line for line in lines if line.get("kind") == "module"]
pipelines = [line for line in lines if line.get("kind") == "pipeline"]
failures = []


def fail(message):
    failures.append(message)


def roles(pipeline):
    return {role["role"] for role in pipeline.get("roles", [])}


if len(modules) != 5:
    fail(f"expected 5 module lines, got {len(modules)}")
if len(pipelines) != 10:
    fail(f"expected 10 pipeline lines, got {len(pipelines)}")
hashes = {module["hash"] for module in modules}
if len(hashes) != len(modules):
    fail("module hashes are not unique")
for pipeline in pipelines:
    for stage in pipeline.get("stages", []) + pipeline.get("library_stages", []):
        if stage["hash"] not in hashes:
            fail(f"pipeline {pipeline.get('id')} refers to unknown module {stage['hash']}")

color_depth = [
    pipeline
    for pipeline in pipelines
    if pipeline.get("color_formats") == ["R8G8B8A8_UNORM"]
    and pipeline.get("depth_format") == "D32_SFLOAT"
]
if len(color_depth) != 1:
    fail("no colour+depth pipeline")
elif "depth_only" not in roles(color_depth[0]) or "shadow" in roles(color_depth[0]):
    fail("colour+depth pipeline must be depth_only and not shadow")

shadow = [
    pipeline
    for pipeline in pipelines
    if pipeline.get("color_formats") == [] and pipeline.get("depth_format") == "D32_SFLOAT"
]
if len(shadow) != 2:
    fail(f"expected render-pass and dynamic depth-only pipelines, got {len(shadow)}")
elif any("shadow" not in roles(pipeline) for pipeline in shadow):
    fail("a depth-only pass is not a shadow pipeline")

hdr = [
    pipeline
    for pipeline in pipelines
    if pipeline.get("color_formats") == ["R16G16B16A16_SFLOAT"] * 4
]
if len(hdr) != 2:
    fail(f"expected HDR formats on render-pass and dynamic pipelines, got {len(hdr)}")
for pipeline in hdr:
    if "gbuffer" not in roles(pipeline) or "hdr_scene" not in roles(pipeline):
        fail(f"HDR pipeline {pipeline.get('id')} lacks gbuffer/hdr_scene")

ui = [
    pipeline
    for pipeline in pipelines
    if pipeline.get("color_formats") == ["R8G8B8A8_UNORM"]
    and "depth_format" not in pipeline
    and pipeline.get("blend_any") is True
]
if len(ui) != 1:
    fail("no blended colour-only (UI) pipeline")
else:
    pipeline = ui[0]
    if "ui_2d" not in roles(pipeline):
        fail("blended colour-only pipeline is not ui_2d")
    if pipeline.get("depth_test") is not False or pipeline.get("depth_write") is not False:
        fail("UI pipeline must report known depth test/write off")

compute = [pipeline for pipeline in pipelines if pipeline.get("pipeline_type") == "compute"]
if len(compute) != 1:
    fail(f"expected one compute pipeline, got {len(compute)}")
elif "compute_resample" not in roles(compute[0]):
    fail("blur compute pipeline is not compute_resample")

# BINE_SHADER_FRAMES=1:1: one command buffer with a shadow, a G-buffer, a depth-only dynamic
# shadow and a final pass.
frame_passes = [line for line in lines if line.get("type") == "frame_pass"]
frame_pipelines = [line for line in lines if line.get("type") == "frame_pipeline"]
dispatches = [line for line in lines if line.get("type") == "frame_dispatch"]
if len(frame_passes) != 4:
    fail(f"expected 4 frame_pass lines, got {len(frame_passes)}")
if len(frame_pipelines) != 4:
    fail(f"expected 4 frame_pipeline lines, got {len(frame_pipelines)}")
if len(dispatches) != 1:
    fail(f"expected 1 frame_dispatch line, got {len(dispatches)}")
for line in frame_pipelines + dispatches:
    if not line.get("pipeline"):
        fail("a frame line has no pipeline id")
    for stage in line.get("stages", []):
        if stage.get("hash") not in hashes:
            fail(f"frame pipeline refers to unknown module {stage.get('hash')}")

if len(frame_passes) == 4:
    shadow_pass, gbuffer_pass, depth_pass, final_pass = frame_passes
    for line in frame_passes + frame_pipelines + dispatches:
        if line.get("frame") != 1:
            fail(f"expected frame 1, got {line.get('frame')}")
    if [shadow_pass.get("pass"), shadow_pass.get("passes")] != [1, 4]:
        fail(f"shadow pass position is {shadow_pass.get('pass')}/{shadow_pass.get('passes')}")
    if shadow_pass.get("colors") != [] or shadow_pass.get("depth") != "D32_SFLOAT":
        fail("shadow pass is not a depth-only D32 target")
    if [shadow_pass.get("extent"), shadow_pass.get("square"),
        shadow_pass.get("power_of_two")] != [[1024, 1024], True, True]:
        fail("shadow pass is not a square 1024x1024 power-of-two target")
    if shadow_pass.get("swapchain") is not False or shadow_pass.get("final") is not False:
        fail("shadow pass must not be the final/swapchain pass")
    if shadow_pass.get("load") != [] or shadow_pass.get("store") != []:
        fail("a depth-only pass must have no colour load/store arrays")
    if shadow_pass.get("depth_load") != "clear" or shadow_pass.get("depth_store") != "store":
        fail("shadow pass depth load/store operations are not clear/store")
    # Two draws: the second one follows a compute pipeline bind and must still be the graphics
    # pipeline of the pass.
    if shadow_pass.get("draws") != 2:
        fail(f"the shadow pass has {shadow_pass.get('draws')} draws, expected 2")

    if gbuffer_pass.get("color_count") != 3:
        fail(f"G-buffer pass has {gbuffer_pass.get('color_count')} colour attachments")
    if gbuffer_pass.get("colors") != ["R16G16B16A16_SFLOAT"] * 3:
        fail(f"G-buffer formats are {gbuffer_pass.get('colors')}")
    if gbuffer_pass.get("scale") != [0.5, 0.5]:
        fail(f"G-buffer scale is {gbuffer_pass.get('scale')}, expected [0.5, 0.5]")

    # Depth-only dynamic pass: the four-target pipeline was still bound from before, but the
    # pass has no colour targets and the depth formats come from the pipeline bound inside.
    if [depth_pass.get("pass"), depth_pass.get("passes")] != [3, 4]:
        fail(f"depth pass position is {depth_pass.get('pass')}/{depth_pass.get('passes')}")
    if depth_pass.get("kind") != "dynamic_rendering":
        fail("the depth-only pass did not go through vkCmdBeginRendering")
    if depth_pass.get("colors") != [] or depth_pass.get("color_count") != 0:
        fail(f"depth-only pass has colour targets: {depth_pass.get('colors')}")
    if depth_pass.get("depth") != "D32_SFLOAT" or depth_pass.get("depth_count") != 1:
        fail("depth-only pass did not take the depth format from the bound pipeline")
    if depth_pass.get("square") is not True or depth_pass.get("power_of_two") is not True:
        fail("depth-only pass is not a square power-of-two target")

    if [final_pass.get("extent"), final_pass.get("swapchain"), final_pass.get("final")] != \
            [[1920, 1080], True, True]:
        fail("final pass is not the 1920x1080 swapchain/final target")
    if final_pass.get("kind") != "dynamic_rendering":
        fail("final pass did not go through vkCmdBeginRendering")
    if final_pass.get("colors") != ["R16G16B16A16_SFLOAT"] or \
            final_pass.get("color_count") != 1 or final_pass.get("formats_known") is not True:
        fail("dynamic-rendering final pass lost the formats of the bound pipeline")
    if final_pass.get("scale") != [1.0, 1.0]:
        fail(f"final pass scale is {final_pass.get('scale')}")
    if final_pass.get("fullscreen_triangle") is not True or final_pass.get("draws") != 1:
        fail("final pass is not one full-screen triangle draw")

if len(frame_pipelines) == 4:
    by_pass = {line.get("pass"): line for line in frame_pipelines}
    first = by_pass.get(1, {})
    if first.get("draws") != 2 or first.get("pipeline_type") != "graphics":
        fail("the draw after a compute bind is not attributed to the graphics pipeline")
    elif any(stage.get("stage") == "compute" for stage in first.get("stages", [])):
        fail("the shadow pass was attributed to the compute pipeline")
    if "shadow" not in roles(by_pass.get(1, {})):
        fail("the shadow pass pipeline has no shadow role")
    elif "frame pass 1/4" not in " ".join(
            reason for role in by_pass[1].get("roles", []) for reason in role.get("reasons", [])):
        fail("the shadow role has no frame reason")
    if "gbuffer" not in roles(by_pass.get(2, {})):
        fail("the 3-target pass pipeline has no gbuffer role")
    if "shadow" not in roles(by_pass.get(3, {})):
        fail("the depth-only dynamic pass pipeline has no shadow role")
    elif not any("frame pass 3/4" in reason
                 for role in by_pass[3].get("roles", [])
                 for reason in role.get("reasons", [])):
        fail("the dynamic shadow role has no frame reason")
    final = by_pass.get(4, {})
    if "postfx" not in roles(final):
        fail("the full-screen HDR pass pipeline has no frame postfx role")
    elif not any("frame pass 4/4" in reason
                 for role in final.get("roles", []) for reason in role.get("reasons", [])):
        fail("the final pass role has no frame reason")

if len(dispatches) == 1:
    dispatch = dispatches[0]
    if dispatch.get("groups") != [120, 68, 1]:
        fail(f"dispatch groups are {dispatch.get('groups')}")
    if dispatch.get("after_pass") != 3:
        fail(f"dispatch after_pass is {dispatch.get('after_pass')}")
    if dispatch.get("extent") != [960, 544]:
        fail(f"dispatch extent is {dispatch.get('extent')}")
    if dispatch.get("pipeline_type") != "compute":
        fail("dispatch pipeline is not compute")

if failures:
    for failure in failures:
        print(f"FAIL: {failure}", file=sys.stderr)
    sys.exit(1)
print(f"layer catalog: {len(modules)} modules, {len(pipelines)} pipelines, roles OK")
