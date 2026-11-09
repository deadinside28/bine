// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Helpers shared by the EmitContext definition files (not a public header).
#pragma once

#include "shader/backend/spirv/spirv_emit_context.h"

namespace Shader::Backend::SPIRV::Detail {

inline constexpr u32 NumVertices(::Gcn::PrimitiveType type) {
    switch (type) {
    case ::Gcn::PrimitiveType::PointList:
        return 1u;
    case ::Gcn::PrimitiveType::LineList:
    case ::Gcn::PrimitiveType::LineStrip:
        return 2u;
    case ::Gcn::PrimitiveType::TriangleList:
    case ::Gcn::PrimitiveType::TriangleStrip:
    case ::Gcn::PrimitiveType::RectList:
        return 3u;
    case ::Gcn::PrimitiveType::AdjTriangleList:
        return 6u;
    case ::Gcn::PrimitiveType::AdjLineList:
        return 4u;
    default:
        UNREACHABLE();
    }
}

inline const VectorIds& GetAttributeType(EmitContext& context, ::Gcn::NumberFormat number_format) {
    switch (GetNumberClass(number_format)) {
    case ::Gcn::NumberClass::Float:
        return context.F32;
    case ::Gcn::NumberClass::Sint:
        return context.S32;
    case ::Gcn::NumberClass::Uint:
        return context.U32;
    default:
        break;
    }
    UNREACHABLE_MSG("Invalid attribute type {}", number_format);
}

} // namespace Shader::Backend::SPIRV::Detail
