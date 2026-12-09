// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "textures/view_trace.h"

namespace BineCore::Textures {

ViewTraceRegistry& ViewTraceRegistry::Instance() noexcept {
    static ViewTraceRegistry instance;
    return instance;
}

void ViewTraceRegistry::Register(const BineGpuViewTraceInfo& info) noexcept {
    if (!IsEnabled() || info.view == 0ull) {
        return;
    }
    std::scoped_lock lk{mutex_};
    const uint32_t cur = CurrentPass();
    auto& entry = table_[info.view];
    const bool was_freed = entry.freed;
    const uint32_t prev_freed_age = was_freed ? (cur - entry.freed_pass) : 0u;
    entry.info = info;
    if (entry.info.created_pass == 0u) {
        entry.info.created_pass = cur;
    }
    entry.freed = false;
    entry.reused = was_freed;
    entry.previous_freed_age = prev_freed_age;
}

void ViewTraceRegistry::Unregister(uint64_t view_handle) noexcept {
    if (!IsEnabled() || view_handle == 0ull) {
        return;
    }
    std::scoped_lock lk{mutex_};
    const auto it = table_.find(view_handle);
    if (it != table_.end()) {
        it->second.freed = true;
        it->second.freed_pass = CurrentPass();
    }
}

void ViewTraceRegistry::Lookup(uint64_t view_handle, BineGpuViewTraceLookup& out_lookup) noexcept {
    bine_gpu_view_trace_lookup_init(&out_lookup);
    if (!IsEnabled() || view_handle == 0ull) {
        return;
    }
    std::scoped_lock lk{mutex_};
    const auto it = table_.find(view_handle);
    if (it == table_.end()) {
        return;
    }
    const uint32_t cur = CurrentPass();
    out_lookup.info = it->second.info;
    out_lookup.known = 1u;
    out_lookup.freed = it->second.freed ? 1u : 0u;
    out_lookup.reused = it->second.reused ? 1u : 0u;
    out_lookup.age = cur - it->second.info.created_pass;
    out_lookup.freed_age = it->second.freed ? (cur - it->second.freed_pass) : 0u;
    out_lookup.previous_freed_age = it->second.previous_freed_age;
}

} // namespace BineCore::Textures
