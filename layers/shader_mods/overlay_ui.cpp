// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: the Insert menu's draw list (overlay_ui.h).

#include "overlay_ui.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace BineShaderMods::Overlay {

namespace {

constexpr float kFontCell = 8.0f;
constexpr int kAtlasColumns = 16;
constexpr int kAtlasRows = 8;

struct Color {
    float r;
    float g;
    float b;
    float a;
};

constexpr Color kPanel{0.035f, 0.045f, 0.065f, 0.90f};
constexpr Color kHeader{0.08f, 0.28f, 0.44f, 0.96f};
constexpr Color kSelection{0.12f, 0.38f, 0.56f, 0.96f};
constexpr Color kText{0.92f, 0.95f, 1.00f, 1.00f};
constexpr Color kDim{0.64f, 0.70f, 0.78f, 1.00f};
constexpr Color kAccent{0.45f, 0.85f, 1.00f, 1.00f};
constexpr Color kDisabled{0.42f, 0.44f, 0.48f, 1.00f};

int TextScale(uint32_t width, uint32_t height) {
    if (width >= 2300 || height >= 1300) {
        return 3;
    }
    if (width >= 1100 || height >= 620) {
        return 2;
    }
    return 1;
}

size_t Length(const char* text) {
    return text != nullptr ? std::strlen(text) : 0;
}

float TextWidth(const char* text, float advance) {
    return static_cast<float>(Length(text)) * advance;
}

void AddRect(UiDrawList* out, float x0, float y0, float x1, float y1, const Color& color) {
    if (x1 <= x0 || y1 <= y0) {
        return;
    }
    const UiVertex a{x0, y0, -1.0f, -1.0f, color.r, color.g, color.b, color.a};
    const UiVertex b{x1, y0, -1.0f, -1.0f, color.r, color.g, color.b, color.a};
    const UiVertex c{x1, y1, -1.0f, -1.0f, color.r, color.g, color.b, color.a};
    const UiVertex d{x0, y1, -1.0f, -1.0f, color.r, color.g, color.b, color.a};
    out->vertices.push_back(a);
    out->vertices.push_back(b);
    out->vertices.push_back(c);
    out->vertices.push_back(a);
    out->vertices.push_back(c);
    out->vertices.push_back(d);
}

void AddGlyph(UiDrawList* out, char character, float x, float y, float cell, const Color& color) {
    unsigned char code = static_cast<unsigned char>(character);
    if (code < 32 || code > 127) {
        code = '?';
    }
    const int glyph = static_cast<int>(code) - 32;
    if (glyph < 0 || glyph >= 96) {
        return;
    }
    const int column = glyph % kAtlasColumns;
    const int row = glyph / kAtlasColumns;
    const float u0 = static_cast<float>(column * 8) / static_cast<float>(kAtlasColumns * 8);
    const float v0 = static_cast<float>(row * 8) / static_cast<float>(kAtlasRows * 8);
    const float u1 = static_cast<float>(column * 8 + 8) / static_cast<float>(kAtlasColumns * 8);
    const float v1 = static_cast<float>(row * 8 + 8) / static_cast<float>(kAtlasRows * 8);
    const float x1 = x + cell;
    const float y1 = y + cell;
    const UiVertex a{x, y, u0, v0, color.r, color.g, color.b, color.a};
    const UiVertex b{x1, y, u1, v0, color.r, color.g, color.b, color.a};
    const UiVertex c{x1, y1, u1, v1, color.r, color.g, color.b, color.a};
    const UiVertex d{x, y1, u0, v1, color.r, color.g, color.b, color.a};
    out->vertices.push_back(a);
    out->vertices.push_back(b);
    out->vertices.push_back(c);
    out->vertices.push_back(a);
    out->vertices.push_back(c);
    out->vertices.push_back(d);
}

float AddText(UiDrawList* out, const char* text, float x, float y, float advance, float cell,
              const Color& color, size_t max_characters) {
    if (text == nullptr) {
        return x;
    }
    const size_t length = std::min(Length(text), max_characters);
    for (size_t i = 0; i < length; ++i) {
        AddGlyph(out, text[i], x + static_cast<float>(i) * advance, y, cell, color);
    }
    return x + static_cast<float>(length) * advance;
}

float FitWidth(uint32_t width, int scale) {
    const float margin = static_cast<float>(scale) * 10.0f + 6.0f;
    return static_cast<float>(width) - 2.0f * margin;
}

} // namespace

void BuildUi(const MenuSnapshot& menu, const char* const* status_lines, int status_count,
             uint32_t width, uint32_t height, UiDrawList* out) {
    if (out == nullptr) {
        return;
    }
    out->vertices.clear();
    if (!menu.open || width < 64 || height < 64) {
        return;
    }
    const int scale = TextScale(width, height);
    out->scale = static_cast<uint32_t>(scale);
    const float cell = kFontCell * static_cast<float>(scale);
    const float advance = cell;
    const float line_height = cell + static_cast<float>(scale) * 3.0f;
    const float margin = static_cast<float>(scale) * 10.0f + 6.0f;
    const float padding = static_cast<float>(scale) * 8.0f;
    const float max_width = FitWidth(width, scale);

    const int visible_items = std::clamp(menu.item_count, 0, kMaxMenuItems);
    int status_used = std::clamp(status_count, 0, 6);
    int max_line_characters = 0;
    const auto note_width = [&](const char* text) {
        max_line_characters = std::max(max_line_characters,
                                       static_cast<int>(Length(text)));
    };
    note_width("BINE LAYER  |  Insert menu");
    for (int i = 0; i < visible_items; ++i) {
        max_line_characters = std::max(max_line_characters,
                                       static_cast<int>(Length(menu.items[i].label)) + 2 +
                                           static_cast<int>(Length(menu.items[i].value)));
    }
    for (int i = 0; i < status_used; ++i) {
        note_width(status_lines != nullptr ? status_lines[i] : nullptr);
    }
    note_width("Game input is not captured; keys still reach the game.");
    const float desired_width =
        static_cast<float>(max_line_characters) * advance + 2.0f * padding +
        advance * 2.0f;
    const float panel_width = std::min(max_width, std::max(desired_width, advance * 28.0f));
    const int line_count = 1 + visible_items + 1 + status_used + 1;
    const float panel_height =
        static_cast<float>(line_count) * line_height + 2.0f * padding;
    if (margin + panel_width > static_cast<float>(width)) {
        return;
    }
    const float x0 = margin;
    const float y0 = margin;
    const float x1 = x0 + panel_width;
    const float y1 = std::min(static_cast<float>(height) - margin, y0 + panel_height);
    AddRect(out, x0, y0, x1, y1, kPanel);
    AddRect(out, x0, y0, x1, y0 + line_height * 1.35f + padding * 0.35f, kHeader);
    AddRect(out, x0, y1 - static_cast<float>(scale), x1, y1, kAccent);

    float y = y0 + padding * 0.45f;
    const float text_x = x0 + padding;
    const float right_x = x1 - padding;
    const size_t max_label_characters =
        std::max<size_t>(4, static_cast<size_t>(std::max<float>(
                                4.0f, (right_x - text_x) / advance) / 2.0f));
    AddText(out, "BINE LAYER", text_x, y, advance, cell, kAccent, 64);
    const char* title = "Insert menu";
    AddText(out, title, right_x - TextWidth(title, advance), y, advance, cell, kText, 64);
    y += line_height * 1.35f;

    for (int i = 0; i < visible_items; ++i) {
        const MenuItemSnapshot& item = menu.items[i];
        if (item.selected) {
            AddRect(out, x0 + static_cast<float>(scale) * 2.0f, y - 1.0f * scale,
                    x1 - static_cast<float>(scale) * 2.0f, y + line_height - scale,
                    kSelection);
            AddText(out, ">", x0 + static_cast<float>(scale) * 3.0f, y, advance, cell,
                    kAccent, 1);
        }
        const Color label_color = item.enabled ? kText : kDisabled;
        AddText(out, item.label, text_x, y, advance, cell, label_color,
                max_label_characters);
        const size_t value_length = Length(item.value);
        const size_t max_value_characters =
            std::max<size_t>(4, static_cast<size_t>(std::max<float>(
                                    4.0f, (right_x - text_x) / advance) / 2.0f));
        const size_t shown = std::min(value_length, max_value_characters);
        const float value_x = right_x - static_cast<float>(shown) * advance;
        const Color value_color = !item.enabled ? kDisabled : (item.restart ? kDim : kText);
        AddText(out, item.value, value_x, y, advance, cell, value_color, shown);
        y += line_height;
    }

    AddRect(out, text_x, y + line_height * 0.15f, right_x, y + line_height * 0.15f + scale,
            kDim);
    y += line_height * 0.55f;
    for (int i = 0; i < status_used; ++i) {
        AddText(out, status_lines[i], text_x, y, advance, cell, kDim,
                static_cast<size_t>(std::max<float>(4.0f, (right_x - text_x) / advance)));
        y += line_height;
    }
    AddText(out, "Game input is not captured; keys still reach the game.", text_x, y, advance,
            cell, kDim,
            static_cast<size_t>(std::max<float>(4.0f, (right_x - text_x) / advance)));
}

} // namespace BineShaderMods::Overlay
