// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: the Insert menu's draw list (overlay_ui.h) in OptiScaler / bbport style.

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

constexpr Color kPanel{0.055f, 0.063f, 0.082f, 0.92f};
constexpr Color kHeader{0.085f, 0.105f, 0.145f, 0.98f};
constexpr Color kBorder{0.20f, 0.56f, 0.80f, 0.55f};
constexpr Color kTabActive{0.14f, 0.36f, 0.54f, 0.95f};
constexpr Color kTabInactive{0.07f, 0.085f, 0.115f, 0.85f};
constexpr Color kSelection{0.14f, 0.32f, 0.48f, 0.92f};
constexpr Color kSliderTrack{0.14f, 0.17f, 0.22f, 1.00f};
constexpr Color kSliderFill{0.25f, 0.72f, 0.95f, 1.00f};
constexpr Color kSeparator{0.24f, 0.28f, 0.35f, 0.85f};
constexpr Color kText{0.94f, 0.96f, 0.99f, 1.00f};
constexpr Color kDim{0.62f, 0.68f, 0.76f, 1.00f};
constexpr Color kAccent{0.35f, 0.82f, 1.00f, 1.00f};
constexpr Color kDisabled{0.42f, 0.44f, 0.48f, 1.00f};
constexpr Color kSuccess{0.35f, 0.90f, 0.55f, 1.00f};
constexpr Color kWarning{0.95f, 0.75f, 0.30f, 1.00f};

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

void BuildUi(const MenuSnapshot& menu, const char* const* /*status_lines*/, int /*status_count*/,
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
    const float s = static_cast<float>(scale);
    const float cell = kFontCell * s;
    const float advance = cell;
    const float line_height = cell + s * 4.0f;
    const float margin = s * 10.0f + 6.0f;
    const float padding = s * 8.0f;
    const float max_width = FitWidth(width, scale);
    if (max_width <= advance * 12.0f) {
        return;
    }

    const int visible_items = std::clamp(menu.item_count, 0, kMaxMenuItems);
    const char* footer_hint =
        "Up/Dn: nav  L/R: set  Tab: section  Ent: act  Ins: close";

    int max_chars = static_cast<int>(Length("BINE LAYER")) + 3 +
                    static_cast<int>(Length(menu.header_badge));
    for (int i = 0; i < visible_items; ++i) {
        const int extra = menu.items[i].is_slider ? 12 : 4;
        max_chars = std::max(max_chars,
                             static_cast<int>(Length(menu.items[i].label)) + extra +
                                 static_cast<int>(Length(menu.items[i].value)));
    }
    max_chars = std::max(max_chars, 44);
    const float desired_width = static_cast<float>(max_chars) * advance + 2.0f * padding;
    const float panel_width = std::min(max_width, std::max(desired_width, advance * 36.0f));

    const float header_h = line_height * 1.45f;
    const float tab_h = line_height * 1.30f;
    const float rows_h = static_cast<float>(visible_items) * line_height;
    const float footer_h = line_height * 1.35f;
    const float panel_height = padding * 0.5f + header_h + tab_h + padding * 0.4f + rows_h +
                               padding * 0.5f + footer_h;

    const float x0 = margin;
    const float y0 = margin;
    const float x1 = x0 + panel_width;
    const float y1 = std::min(static_cast<float>(height) - margin, y0 + panel_height);
    if (x1 <= x0 || y1 <= y0) {
        return;
    }

    // Panel background and subtle border
    AddRect(out, x0, y0, x1, y1, kPanel);
    AddRect(out, x0, y0, x1, y0 + s, kBorder);
    AddRect(out, x0, y1 - s, x1, y1, kBorder);
    AddRect(out, x0, y0, x0 + s, y1, kBorder);
    AddRect(out, x1 - s, y0, x1, y1, kBorder);

    // Header bar
    AddRect(out, x0 + s, y0 + s, x1 - s, y0 + header_h, kHeader);
    AddRect(out, x0 + s, y0 + header_h - s, x1 - s, y0 + header_h, kAccent);

    const float text_x = x0 + padding;
    const float right_x = x1 - padding;
    const float inner_w = std::max(advance * 8.0f, right_x - text_x);
    const size_t total_cols = static_cast<size_t>((inner_w + 0.001f) / advance);

    float y = y0 + (header_h - cell) * 0.5f;
    AddText(out, "BINE LAYER", text_x, y, advance, cell, kAccent, total_cols);
    if (menu.header_badge[0] != '\0') {
        const size_t max_badge = total_cols > 12 ? total_cols - 12 : 4;
        const size_t badge_len = std::min(Length(menu.header_badge), max_badge);
        AddText(out, menu.header_badge, right_x - static_cast<float>(badge_len) * advance, y,
                advance, cell, kText, badge_len);
    }

    // Tab bar
    float tab_y0 = y0 + header_h + s * 2.0f;
    float tab_y1 = tab_y0 + tab_h - s * 2.0f;
    static constexpr const char* kTabNames[3] = {"Upscaler", "Telemetry", "Profile"};
    const float tab_w = (panel_width - 2.0f * padding) / 3.0f;
    for (int t = 0; t < 3; ++t) {
        const float tx0 = text_x + static_cast<float>(t) * tab_w + s;
        const float tx1 = text_x + static_cast<float>(t + 1) * tab_w - s;
        const bool active = static_cast<int>(menu.tab) == t;
        AddRect(out, tx0, tab_y0, tx1, tab_y1, active ? kTabActive : kTabInactive);
        if (active) {
            AddRect(out, tx0, tab_y1 - s * 1.5f, tx1, tab_y1, kAccent);
        }
        const size_t max_tchars = static_cast<size_t>(std::max(1.0f, (tx1 - tx0) / advance));
        const size_t tlen = std::min(Length(kTabNames[t]), max_tchars);
        const float tw = static_cast<float>(tlen) * advance;
        const float tx = tx0 + std::max(0.0f, (tx1 - tx0 - tw) * 0.5f);
        const float ty = tab_y0 + (tab_y1 - tab_y0 - cell) * 0.5f;
        AddText(out, kTabNames[t], tx, ty, advance, cell, active ? kText : kDim, tlen);
    }

    y = tab_y1 + padding * 0.5f;
    const size_t max_label_cols = std::max<size_t>(4, total_cols / 2);

    // Menu rows
    for (int i = 0; i < visible_items; ++i) {
        if (y + line_height > y1 - footer_h) {
            break;
        }
        const MenuItemSnapshot& item = menu.items[i];
        if (item.selected && !item.is_readonly) {
            AddRect(out, x0 + s * 3.0f, y, x1 - s * 3.0f, y + line_height - s, kSelection);
            AddRect(out, x0 + s * 3.0f, y, x0 + s * 5.0f, y + line_height - s, kAccent);
        }
        const float text_y = y + (line_height - cell) * 0.5f - s * 0.5f;
        const Color label_color =
            !item.enabled ? kDisabled : (item.is_readonly ? kDim : kText);
        AddText(out, item.label, text_x, text_y, advance, cell, label_color, max_label_cols);

        if (item.is_slider) {
            const float clamped = std::clamp(item.slider_value, 0.0f, 1.0f);
            const size_t val_len = Length(item.value);
            const float val_w = static_cast<float>(val_len) * advance;
            const float val_x = right_x - val_w;
            AddText(out, item.value, val_x, text_y, advance, cell, kText, val_len);

            const float track_w = std::min(advance * 10.0f, std::max(advance * 4.0f, inner_w * 0.28f));
            const float track_x1 = val_x - advance;
            const float track_x0 = track_x1 - track_w;
            const float track_h = std::max(s * 3.0f, cell * 0.55f);
            const float track_y0 = text_y + (cell - track_h) * 0.5f;
            const float track_y1 = track_y0 + track_h;
            if (track_x0 > text_x + static_cast<float>(Length(item.label)) * advance + advance) {
                AddRect(out, track_x0, track_y0, track_x1, track_y1, kSliderTrack);
                AddRect(out, track_x0, track_y0, track_x0 + track_w * clamped, track_y1,
                        kSliderFill);
            }
        } else {
            std::string display_val = item.value;
            if (!item.is_readonly && item.selected &&
                std::strcmp(item.label, "Save profile") != 0 &&
                std::strcmp(item.label, "Reset defaults") != 0 &&
                std::strcmp(item.label, "Close") != 0) {
                display_val = std::string("< ") + item.value + " >";
            }
            const size_t row_label_cols = std::min(Length(item.label), max_label_cols);
            const size_t max_val_cols =
                total_cols > row_label_cols + 2 ? total_cols - row_label_cols - 2 : 4;
            const size_t shown = std::min(display_val.size(), max_val_cols);
            const float value_x = right_x - static_cast<float>(shown) * advance;
            Color value_color = kText;
            if (!item.enabled) {
                value_color = kDisabled;
            } else if (std::strcmp(item.value, "Saved!") == 0) {
                value_color = kSuccess;
            } else if (item.restart) {
                value_color = kWarning;
            } else if (item.is_readonly) {
                value_color = kText;
            }
            AddText(out, display_val.c_str(), value_x, text_y, advance, cell, value_color, shown);
        }
        y += line_height;
    }

    // Footer separator + keybind hint
    const float sep_y = y1 - footer_h;
    AddRect(out, text_x, sep_y, right_x, sep_y + s, kSeparator);
    const float hint_y = sep_y + (footer_h - cell) * 0.5f;
    AddText(out, footer_hint, text_x, hint_y, advance, cell, kDim, total_cols);
}

} // namespace BineShaderMods::Overlay
