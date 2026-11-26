// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: BINE_SHADER_CATALOG=file.jsonl — a line per shader module and per pipeline as
// the game creates them, for finding "the tonemap shader", "the UI shader", "the shadow pass".
// Lines are written only when the variable names an open file; the module/pipeline/render-pass
// facts are also kept in memory for a frame consumer (BINE_FRAME_PIPELINE_PLUGIN or
// BINE_SHADER_FRAMES) that needs the roles and snapshots without a catalog file. Module lines
// carry the SPIR-V facts and roles (spirv_info.h, shader_roles.h); pipeline lines carry what
// modules are used together and the attachment formats/state that sharpen the role (a fragment
// shader with no colour outputs is depth-only; a D32 pipeline without colour is a shadow pass).

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <vulkan/vulkan.h>

#include "shader_roles.h"
#include "spirv_info.h"

namespace BineShaderMods::Catalog {

/// A stage of a pipeline as the catalog knows it.
struct StageRef {
    Stage stage = Stage::Unknown;
    uint64_t hash = 0;
    std::string name;
};

/// The attachments of a render-pass subpass (VkFormat / VkAttachmentLoadOp / VkAttachmentStoreOp
/// values; 0 is undefined).
struct RenderPassFacts {
    std::vector<uint32_t> color_formats;
    std::vector<uint32_t> color_load_ops;
    std::vector<uint32_t> color_store_ops;
    /// VkImageLayout of each colour reference of the subpass, parallel to color_formats: the
    /// layout of an attachment while the subpass's draws run (not the attachment's initialLayout,
    /// which only describes the moment before the pass begins).
    std::vector<uint32_t> color_layouts;
    /// VkImageLayout each colour attachment has after vkCmdEndRenderPass (attachment finalLayout),
    /// parallel to color_formats. A deferred insertion executes after the pass and must use this
    /// layout as the image's current one.
    std::vector<uint32_t> color_final_layouts;
    /// Framebuffer attachment indices of the subpass's colour targets, in subpass order, so a
    /// caller can pick the right views when resolve/input attachments sit between them.
    std::vector<uint32_t> color_attachment_indices;
    uint32_t depth_format = 0;
    uint32_t stencil_format = 0;
    uint32_t depth_load_op = 0;
    uint32_t depth_store_op = 0;
    uint32_t depth_layout = 0;
    uint32_t depth_final_layout = 0;
    uint32_t depth_attachment_index = VK_ATTACHMENT_UNUSED;
    uint32_t samples = 1;
};

/// What a frame record needs of a pipeline the game created.
struct PipelineSnapshot {
    uint64_t id = 0;
    bool compute = false;
    bool ray_tracing = false; ///< created by vkCreateRayTracingPipelinesKHR
    VkPipelineLayout layout = VK_NULL_HANDLE; ///< for descriptor-set isolation between layouts
    uint32_t local_size[3] = {0, 0, 0};
    std::vector<StageRef> stages;         ///< stages of the linked pipeline's create info
    std::vector<StageRef> library_stages; ///< stages that came from pipeline libraries
    std::vector<StageRef> all_stages;     ///< stages + library_stages, for roles
    PipelineFacts facts;
    /// Static viewport/scissor from VkPipelineViewportStateCreateInfo (first viewport/scissor).
    bool viewport_known = false;
    float viewport[4] = {0.0f, 0.0f, 0.0f, 0.0f}; ///< x, y, width, height
    bool scissor_known = false;
    int32_t scissor[4] = {0, 0, 0, 0}; ///< x, y, width, height
    bool dynamic_viewport = false;
    bool dynamic_scissor = false;
};

/// Whether module/pipeline/render-pass facts are kept in memory at all: BINE_SHADER_CATALOG names
/// a file, or a frame consumer (BINE_FRAME_PIPELINE_PLUGIN / BINE_SHADER_FRAMES) needs the roles
/// and snapshots even when no JSONL is written.
bool TrackingEnabled();

/// Whether BINE_SHADER_CATALOG names an open file. Only then are JSONL lines written; the
/// in-memory facts above exist without it.
bool FileEnabled();

/// A module the game created: parsed once, written once. `name` is the layer's stable name
/// (shader_names.h) or empty; `replaced` marks a module a mod replaced in this run.
void NoteModule(uint64_t hash, const std::string& name, const uint32_t* code, size_t bytes,
                bool replaced);

/// A name that arrives after the module (vkSetDebugUtilsObjectNameEXT).
void NoteName(uint64_t hash, const std::string& name);

/// The original hash of a module the layer created, kept separately from shader_names.h: a module
/// a mod replaced has no Names hash (it would be substituted again), but pipelines and the catalog
/// still need to name it.
void NoteModuleHandle(VkShaderModule module, uint64_t hash);
void ForgetModuleHandle(VkShaderModule module);
uint64_t ModuleHash(VkShaderModule module);

/// Render passes, so pipelines created from a render pass get its attachment formats.
void NoteRenderPass(VkRenderPass pass, const VkRenderPassCreateInfo* info);
void NoteRenderPass(VkRenderPass pass, const VkRenderPassCreateInfo2* info);
void ForgetRenderPass(VkRenderPass pass);
/// The subpass's attachments for a frame record (BINE_SHADER_FRAMES).
bool LookupRenderPass(VkRenderPass pass, uint32_t subpass, RenderPassFacts* facts);

/// Pipelines the game created successfully (`pipelines[i]` from `infos[i]`).
void NotePipelines(uint32_t count, const VkGraphicsPipelineCreateInfo* infos,
                   const VkPipeline* pipelines);
void NotePipelines(uint32_t count, const VkComputePipelineCreateInfo* infos,
                   const VkPipeline* pipelines);
void NotePipelines(uint32_t count, const VkRayTracingPipelineCreateInfoKHR* infos,
                   const VkPipeline* pipelines);
void ForgetPipeline(VkPipeline pipeline);

/// Drops the handle-keyed device state (pipelines, render passes, module handles) when the last
/// VkDevice is destroyed: a later device may reuse the numeric handles. Content-addressed module
/// facts stay (the catalog file already describes them).
void ResetDeviceState();

/// A pipeline for a frame record; false when the game's pipeline is unknown (already destroyed or
/// created before the catalog was on).
bool LookupPipeline(VkPipeline pipeline, PipelineSnapshot* snapshot);
/// Returns the immutable shared snapshot for `pipeline` without deep-copying vectors/strings.
std::shared_ptr<const PipelineSnapshot> LookupPipelineShared(VkPipeline pipeline);

/// The roles of `stages` with pipeline facts (and, when set, `facts.frame`), merged by role name.
std::vector<RoleVerdict> ClassifyStages(const std::vector<StageRef>& stages,
                                        const PipelineFacts& facts);

/// Whether `stage` of the pipeline declares a sampled-image or input-attachment read. A
/// scene->output composite reads the scene through one even when bindless/descriptor-buffer
/// tracking cannot name the concrete view; a pass that only renders geometry declares none.
/// Unknown module metadata returns true (do not veto on a missing record).
bool StageReadsColor(const std::vector<StageRef>& stages, Stage stage);

/// Appends an already-built JSON object as one line (frame records share the catalog's file).
void AppendLine(const std::string& line);

} // namespace BineShaderMods::Catalog
