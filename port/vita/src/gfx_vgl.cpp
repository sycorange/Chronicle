// The PS Vita renderer (Phase 2 of the Vita port), on vitaGL.
//
// It draws each gfx call as the game makes it, straight into the back buffer, instead of recording
// display lists and replaying them as Kazarov's Vulkan renderer does: the console builds turn frame
// interpolation off, so a tick's drawing is shown once, at its present. Phase 2 covers what the
// title screen needs: textures (RGBA and the PS2's 8-bit paletted ones), 2D draws with the GS
// blend modes, alpha test, scissor, depth and clears, letterboxed into the 960x544 screen. 3D meshes,
// off-screen render targets and fog are left for Phase 3 (they are accepted and skipped).
//
// vitaGL compiles its shaders on the Vita with SceShaccCg, which homebrew loads from
// ur0:data/libshacccg.suprx (extracted with ShaRKBR33D).

#include "gfx/displaylist.hpp"
#include "gfx/gfx.hpp"

#include <vitaGL.h>
#include <psp2/kernel/processmgr.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <sys/stat.h>
#include <unordered_map>
#include <vector>

namespace gfx {

namespace {

constexpr uint32_t kScreenWidth = 960;
constexpr uint32_t kScreenHeight = 544;

struct VglTexture {
    TextureInfo           info{};
    GLuint                gl = 0;
    bool                  indexed = false;
    std::vector<uint8_t>  indices;      // Index8 texels, kept to convert with the bound palette
    TextureHandle         converted_palette = kNullTexture;
    uint32_t              converted_generation = 0;
    bool                  dirty = true;
    bool                  is_palette = false;
    std::array<uint32_t, 256> palette{}; // when is_palette
    uint32_t              palette_generation = 1;
    bool                  is_target = false;
    GLuint                fbo = 0;      // render targets: the framebuffer drawing into gl
    GLuint                depth = 0;    // and its depth-stencil renderbuffer
};

struct VglState {
    RendererConfig                                    config;
    bool                                              initialised = false;
    bool                                              ready = false; // vitaGL up and running
    bool                                              in_frame = false;
    bool                                              recording = false;
    TextureHandle                                     target = kMainTarget;
    TextureHandle                                     canonical[2] = {kNullTexture, kNullTexture}; // main image, ping-pong
    int                                               current = 0;            // canonical[current] is kMainTarget
    TextureHandle                                     display = kNullTexture; // display renders: tick image + overlays
    TextureHandle                                     main_override = kNullTexture; // what kMainTarget means right now
    GLuint                                            bound_fbo = ~0u;        // what is bound now (~0: unknown)
    float                                             target_sx = 1.0f, target_sy = 1.0f; // logical to target pixels
    TextureHandle                                     next_texture = 3;
    MeshHandle                                        next_mesh = 1;
    std::unordered_map<TextureHandle, VglTexture>     textures;
    std::map<std::string, TextureHandle, std::less<>> named;
    FrameLayout                                       layout;
    UiAnchor                                          anchor;
    float                                             render_scale = 1.0f;
    InterpKey                                         interp_key = 0;
    bool                                              no_interpolation = false;
    Interp2D                                          interp_2d;
    std::vector<float>                                positions;
    std::vector<float>                                uvs;
    std::vector<uint8_t>                              colors;
    std::vector<uint32_t>                             rgba_scratch;
    uint64_t                                          frames = 0;
    uint64_t                                          draws_this_frame = 0;
    uint64_t                                          skipped_target = 0;
    uint64_t                                          skipped_texture = 0;
    uint64_t                                          skipped_other = 0;
    uint64_t                                          mesh_draws = 0, prog0_draws = 0, skinned_skipped = 0;
    // Profiling, per 300 presents: microseconds and counts.
    uint64_t prof_canonical_us = 0, prof_present_us = 0, prof_mesh_cpu_us = 0, prof_convert_us = 0;
    uint64_t prof_conversions = 0, prof_convert_texels = 0, prof_mesh_vertices = 0, prof_fbo_binds = 0;
    uint64_t prof_window_start = 0;
    // A mesh draw's range, expanded once; its colours are kept while the lighting inputs stay the same.
    struct MeshRange {
        std::vector<float>   positions, uvs;
        std::vector<uint8_t> colors;
        uint64_t             color_key = 0;
        std::vector<Vertex3D> expanded; // for the GPU path
        GLuint               vbo = 0;
    };
    struct MeshData {
        std::vector<Vertex3D> vertices;
        std::vector<uint32_t> indices;
        std::unordered_map<uint64_t, MeshRange> ranges; // by first << 32 | count
    };
    uint64_t prof_color_hits = 0, prof_color_misses = 0;
    std::unordered_map<MeshHandle, MeshData>          meshes;
};

VglState &S() {
    static VglState state;
    return state;
}

// Logs the first few calls of each kind, to show where the frame flow goes on the Vita.
void TraceFirst(const char *what, int &count, const char *detail = "") {
    if (count < 5) {
        std::fprintf(stderr, "gfx: %s #%d %s\n", what, count + 1, detail);
    }
    count++;
}
int g_trace_begin_recording = 0, g_trace_end_recording = 0, g_trace_render_list = 0, g_trace_present_canonical = 0,
    g_trace_draw2d = 0, g_trace_clear = 0, g_trace_begin_frame = 0, g_trace_end_frame = 0, g_trace_present = 0,
    g_trace_create_texture = 0;

constexpr std::array<float, 16> kIdentity = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};

// The 4:3 logical frame letterboxed in the screen.
float FrameScale() { return kScreenHeight / S().config.logical_height; }
float FrameOffsetX() { return (kScreenWidth - S().config.logical_width * FrameScale()) / 2.0f; }

TextureHandle AddTexture(const TextureInfo &info) {
    TextureHandle handle = S().next_texture++;
    VglTexture    texture;
    texture.info = info;
    S().textures[handle] = std::move(texture);
    return handle;
}

TextureInfo TargetInfo(uint32_t w, uint32_t h, bool alpha, bool shares_depth, bool frame) {
    float    scale = S().render_scale;
    uint32_t pw = static_cast<uint32_t>(std::lround(w * scale));
    uint32_t ph = static_cast<uint32_t>(std::lround(h * scale));
    return {w, h, pw, ph, TextureFormat::Rgba8, 1, alpha, true, shares_depth, frame};
}

struct VglTexture;
VglTexture *Resolve(TextureHandle handle);
bool BindTarget(VglTexture *texture);

void OpenFrameIfNeeded() {}

// A new tick image: the last one becomes kPreviousFrame.
void StartTickImage() {
    S().current ^= 1;
    S().main_override = kNullTexture;
    if (!BindTarget(Resolve(kMainTarget))) {
        return;
    }
    glDisable(GL_SCISSOR_TEST);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDepthMask(GL_TRUE);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClearDepth(1.0);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
}

void DrawImageToScreen(VglTexture *image);
bool BindTarget(VglTexture *texture);

// Writes a render target to ux0:data/chronicle/<name>.tga (debugging on hardware).
void DumpTarget(VglTexture *image, const char *name) {
    if (image == nullptr || image->fbo == 0) return;
    BindTarget(image);
    const int w = image->info.pixel_width, h = image->info.pixel_height;
    std::vector<uint8_t> rgba(static_cast<size_t>(w) * h * 4);
    glReadPixels(0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());
    char path[128];
    std::snprintf(path, sizeof path, "ux0:data/chronicle/%s.tga", name);
    std::FILE *file = std::fopen(path, "wb");
    if (file == nullptr) return;
    uint8_t header[18] = {0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, static_cast<uint8_t>(w), static_cast<uint8_t>(w >> 8),
                          static_cast<uint8_t>(h), static_cast<uint8_t>(h >> 8), 32, 0x28}; // top-left origin
    std::fwrite(header, 1, 18, file);
    for (size_t i = 0; i < rgba.size(); i += 4) {
        uint8_t bgra[4] = {rgba[i + 2], rgba[i + 1], rgba[i], rgba[i + 3]};
        std::fwrite(bgra, 1, 4, file);
    }
    std::fclose(file);
    std::fprintf(stderr, "gfx: wrote %s (%dx%d)\n", path, w, h);
}

// Shows an image (a tick's or a display render's) on the screen.
void PresentImage(VglTexture *image) {
    TraceFirst("Present", g_trace_present);
    if (!S().ready) {
        return;
    }
    const uint64_t present_start = sceKernelGetProcessTimeWide();
    DrawImageToScreen(image);
    vglSwapBuffers(GL_FALSE);
    const uint64_t now = sceKernelGetProcessTimeWide();
    S().prof_present_us += now - present_start;
    if (S().frames % 300 == 0 && S().frames > 0) {
        const double secs = (now - S().prof_window_start) / 1e6;
        std::fprintf(stderr, "prof: 300 presents in %.1f s (%.1f fps); per present: canonical %.1f ms, present+swap %.1f ms, "
                     "mesh cpu %.1f ms (colour cache %.0f hits / %.0f misses), palette conversions %.1f (%.0f KB, %.1f ms), mesh vertices %.0f, fbo binds %.1f\n",
                     secs, 300 / secs, S().prof_canonical_us / 300e3, S().prof_present_us / 300e3,
                     S().prof_mesh_cpu_us / 300e3, S().prof_color_hits / 300.0, S().prof_color_misses / 300.0, S().prof_conversions / 300.0, S().prof_convert_texels * 4 / 300.0 / 1024,
                     S().prof_convert_us / 300e3, S().prof_mesh_vertices / 300.0, S().prof_fbo_binds / 300.0);
        S().prof_canonical_us = S().prof_present_us = S().prof_mesh_cpu_us = S().prof_convert_us = 0;
        S().prof_conversions = S().prof_convert_texels = S().prof_mesh_vertices = S().prof_fbo_binds = 0;
        S().prof_color_hits = S().prof_color_misses = 0;
        S().prof_window_start = now;
    }
    if (++S().frames % 300 == 1) {
        std::fprintf(stderr, "gfx: frame %llu, %llu draws since last, %lu textures; skipped: %llu to targets, %llu with "
                     "undrawable textures, %llu other\n",
                     static_cast<unsigned long long>(S().frames), static_cast<unsigned long long>(S().draws_this_frame),
                     static_cast<unsigned long>(S().textures.size()), static_cast<unsigned long long>(S().skipped_target),
                     static_cast<unsigned long long>(S().skipped_texture), static_cast<unsigned long long>(S().skipped_other));
        std::fprintf(stderr, "gfx:   meshes since last: %llu plain, %llu prog0, %llu skinned skipped\n",
                     static_cast<unsigned long long>(S().mesh_draws), static_cast<unsigned long long>(S().prog0_draws),
                     static_cast<unsigned long long>(S().skinned_skipped));
        S().mesh_draws = S().prog0_draws = S().skinned_skipped = 0;
        S().skipped_target = S().skipped_texture = S().skipped_other = 0;
        S().draws_this_frame = 0;
    }
}

bool DrawingToScreen() { return S().target == kMainTarget; }

// The texture behind a handle, with kMainTarget and kPreviousFrame mapped to the canonical images.
VglTexture *Resolve(TextureHandle handle) {
    if (handle == kMainTarget) handle = S().main_override != kNullTexture ? S().main_override : S().canonical[S().current];
    else if (handle == kPreviousFrame) handle = S().canonical[S().current ^ 1];
    auto found = S().textures.find(handle);
    return found == S().textures.end() ? nullptr : &found->second;
}

// Makes the GL texture and framebuffer of a render target.
void CreateTargetGl(VglTexture &texture) {
    const GLsizei w = std::max(1u, texture.info.pixel_width), h = std::max(1u, texture.info.pixel_height);
    glGenTextures(1, &texture.gl);
    glBindTexture(GL_TEXTURE_2D, texture.gl);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glGenFramebuffers(1, &texture.fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, texture.fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, texture.gl, 0);
    glGenRenderbuffers(1, &texture.depth);
    glBindRenderbuffer(GL_RENDERBUFFER, texture.depth);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, w, h);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, texture.depth);
    GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    static int logged = 0;
    if (logged++ < 12) {
        std::fprintf(stderr, "gfx: render target %dx%d (logical %ux%u): fbo %u status %#x\n", w, h, texture.info.width,
                     texture.info.height, texture.fbo, status);
    }
    S().bound_fbo = ~0u;
    // A new target starts cleared, as Vulkan's do.
    glBindFramebuffer(GL_FRAMEBUFFER, texture.fbo);
    glViewport(0, 0, w, h);
    glDisable(GL_SCISSOR_TEST);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDepthMask(GL_TRUE);
    glClearColor(0, 0, 0, 0);
    glClearDepth(1.0);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
}

// Binds a texture's framebuffer and sets the projection so logical units land on its pixels.
// Targets are drawn y up (logical row 0 in texture row 0), so sampling them later needs no flip.
bool BindTarget(VglTexture *texture) {
    if (texture == nullptr || texture->fbo == 0) {
        return false;
    }
    S().target_sx = static_cast<float>(texture->info.pixel_width) / std::max(1u, texture->info.width);
    S().target_sy = static_cast<float>(texture->info.pixel_height) / std::max(1u, texture->info.height);
    if (S().bound_fbo == texture->fbo) {
        return true;
    }
    glBindFramebuffer(GL_FRAMEBUFFER, texture->fbo);
    S().prof_fbo_binds++;
    glViewport(0, 0, texture->info.pixel_width, texture->info.pixel_height);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(0, texture->info.pixel_width, 0, texture->info.pixel_height, 0, -1);
    glMatrixMode(GL_MODELVIEW);
    S().bound_fbo = texture->fbo;
    return true;
}

bool BindCurrentTarget() { return BindTarget(Resolve(S().target)); }

// One textured quad: src (logical texels of the bound texture, size tw x th) onto dst (logical units
// of the bound target), no blending or tests.
void DrawTexturedQuad(float dx, float dy, float dw, float dh, float sx, float sy, float sw, float sh, float tw,
                      float th) {
    const float x0 = dx * S().target_sx, y0 = dy * S().target_sy;
    const float x1 = (dx + dw) * S().target_sx, y1 = (dy + dh) * S().target_sy;
    const float u0 = sx / tw, v0 = sy / th, u1 = (sx + sw) / tw, v1 = (sy + sh) / th;
    const float positions[] = {x0, y0, 0, x1, y0, 0, x1, y1, 0, x0, y0, 0, x1, y1, 0, x0, y1, 0};
    const float uvs[] = {u0, v0, u1, v0, u1, v1, u0, v0, u1, v1, u0, v1};
    static const uint8_t white[24] = {255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
                                      255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255};
    glDisable(GL_BLEND);
    glDisable(GL_ALPHA_TEST);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_SCISSOR_TEST);
    glDepthMask(GL_FALSE);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glEnable(GL_TEXTURE_2D);
    glEnableClientState(GL_VERTEX_ARRAY);
    glEnableClientState(GL_COLOR_ARRAY);
    glEnableClientState(GL_TEXTURE_COORD_ARRAY);
    glVertexPointer(3, GL_FLOAT, 0, positions);
    glColorPointer(4, GL_UNSIGNED_BYTE, 0, white);
    glTexCoordPointer(2, GL_FLOAT, 0, uvs);
    glDrawArrays(GL_TRIANGLES, 0, 6);
}

// An image the size of the letterboxed frame, onto the screen.
void DrawImageToScreen(VglTexture *image) {
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    S().bound_fbo = 0;
    glViewport(0, 0, kScreenWidth, kScreenHeight);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(0, kScreenWidth, kScreenHeight, 0, 0, -1); // y down
    glMatrixMode(GL_MODELVIEW);
    glDisable(GL_SCISSOR_TEST);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    if (image == nullptr || image->gl == 0) {
        return;
    }
    glBindTexture(GL_TEXTURE_2D, image->gl);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    S().target_sx = S().target_sy = 1.0f;
    const float w = static_cast<float>(image->info.pixel_width), h = static_cast<float>(image->info.pixel_height);
    DrawTexturedQuad((kScreenWidth - w) / 2.0f, 0, w, h, 0, 0, 1, 1, 1, 1);
    S().bound_fbo = ~0u;
}

// Converts an Index8 texture with its palette into the GL texture when either changed.
void PrepareIndexed(VglTexture &texture, TextureHandle palette_handle) {
    auto palette = S().textures.find(palette_handle);
    if (palette == S().textures.end() || !palette->second.is_palette) {
        return;
    }
    uint32_t generation = palette->second.palette_generation;
    if (!texture.dirty && texture.converted_palette == palette_handle && texture.converted_generation == generation) {
        return;
    }
    const uint64_t convert_start = sceKernelGetProcessTimeWide();
    uint32_t w = texture.info.pixel_width, h = texture.info.pixel_height;
    auto    &rgba = S().rgba_scratch;
    rgba.resize(static_cast<size_t>(w) * h);
    const auto &colors = palette->second.palette;
    for (size_t i = 0; i < rgba.size() && i < texture.indices.size(); i++) {
        rgba[i] = colors[texture.indices[i]];
    }
    glBindTexture(GL_TEXTURE_2D, texture.gl);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());
    texture.converted_palette = palette_handle;
    texture.converted_generation = generation;
    texture.dirty = false;
    S().prof_conversions++;
    S().prof_convert_texels += static_cast<uint64_t>(w) * h;
    S().prof_convert_us += sceKernelGetProcessTimeWide() - convert_start;
}

// Binds the texture of a draw; false when it cannot be drawn (unknown, a render target, no palette).
bool BindTexture(const TextureBinding &binding, float &u_scale, float &v_scale) {
    VglTexture *resolved = Resolve(binding.texture);
    if (resolved == nullptr || resolved->gl == 0 || (resolved->is_target && resolved->fbo == S().bound_fbo)) {
        return false; // unknown, not made yet, or the target being drawn into
    }
    VglTexture &texture = *resolved;
    if (texture.indexed) {
        PrepareIndexed(texture, binding.palette);
        if (texture.converted_palette == kNullTexture) {
            return false;
        }
    }
    glEnable(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, texture.gl);
    GLint filter = binding.filter == Filter::Linear ? GL_LINEAR : GL_NEAREST;
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filter);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, binding.wrap_u == Wrap::Repeat ? GL_REPEAT : GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, binding.wrap_v == Wrap::Repeat ? GL_REPEAT : GL_CLAMP_TO_EDGE);
    u_scale = 1.0f / std::max(1u, texture.info.width);
    v_scale = 1.0f / std::max(1u, texture.info.height);
    return true;
}

GLenum BlendFactorC(uint8_t c, bool one_minus) {
    switch (c) {
        case 1: return one_minus ? GL_ONE_MINUS_DST_ALPHA : GL_DST_ALPHA;
        default: return one_minus ? GL_ONE_MINUS_SRC_ALPHA : GL_SRC_ALPHA; // 0 source alpha; 2 FIX, in the vertex alpha
    }
}

// GS ALPHA ((A - B) * C >> 7) + D as GL blending. A, B, D: 0 source, 1 destination, 2 zero.
void ApplyBlend(const DrawState &state) {
    if (!state.blend) {
        glDisable(GL_BLEND);
        return;
    }
    const GsBlend &b = state.alpha;
    glEnable(GL_BLEND);
    glBlendEquation(GL_FUNC_ADD);
    if (b.a == 0 && b.b == 1 && b.d == 1) {
        glBlendFunc(BlendFactorC(b.c, false), BlendFactorC(b.c, true)); // mix
    } else if (b.a == 0 && b.b == 2 && b.d == 1) {
        glBlendFunc(BlendFactorC(b.c, false), GL_ONE); // add
    } else if (b.a == 0 && b.b == 2 && b.d == 2) {
        glBlendFunc(BlendFactorC(b.c, false), GL_ZERO);
    } else if (b.a == 1 && b.b == 0 && b.d == 0) {
        glBlendFunc(BlendFactorC(b.c, true), BlendFactorC(b.c, false));
    } else if (b.a == 2 && b.b == 0 && b.d == 1) {
        glBlendEquation(GL_FUNC_REVERSE_SUBTRACT); // dst - src * C
        glBlendFunc(BlendFactorC(b.c, false), GL_ONE);
    } else if (b.a == 1 && b.b == 2 && b.d == 0) {
        glBlendFunc(GL_ONE, BlendFactorC(b.c, false)); // src + dst * C
    } else {
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    }
}

void ApplyState(const DrawState &state) {
    ApplyBlend(state);
    if (state.alpha_test && state.alpha_func != AlphaFunc::Always) {
        static constexpr GLenum kFuncs[] = {GL_NEVER, GL_ALWAYS, GL_LESS, GL_LEQUAL, GL_EQUAL, GL_GEQUAL, GL_GREATER, GL_NOTEQUAL};
        glEnable(GL_ALPHA_TEST);
        glAlphaFunc(kFuncs[static_cast<int>(state.alpha_func)], std::min(1.0f, state.alpha_ref / 128.0f));
    } else {
        glDisable(GL_ALPHA_TEST);
    }
    switch (state.depth_test) {
        case DepthTest::Always:
            glDisable(GL_DEPTH_TEST);
            break;
        case DepthTest::Never:
            glEnable(GL_DEPTH_TEST);
            glDepthFunc(GL_NEVER);
            break;
        case DepthTest::GEqual:
            glEnable(GL_DEPTH_TEST);
            glDepthFunc(GL_LEQUAL); // GS z >= buffer, with z stored as 1 - z
            break;
        case DepthTest::Greater:
            glEnable(GL_DEPTH_TEST);
            glDepthFunc(GL_LESS); // GS z > buffer, with z stored as 1 - z
            break;
    }
    glDepthMask(state.depth_write ? GL_TRUE : GL_FALSE);
    if (state.scissor && std::isfinite(state.scissor_rect.w) && std::isfinite(state.scissor_rect.h)) {
        const float sx = S().target_sx, sy = S().target_sy;
        int x = static_cast<int>(std::floor(state.scissor_rect.x * sx));
        int y = static_cast<int>(std::floor(state.scissor_rect.y * sy));
        int w = static_cast<int>(std::ceil(state.scissor_rect.w * sx));
        int h = static_cast<int>(std::ceil(state.scissor_rect.h * sy));
        glEnable(GL_SCISSOR_TEST);
        glScissor(x, y, std::max(0, w), std::max(0, h)); // targets are drawn y up: logical rows as they are
    } else {
        glDisable(GL_SCISSOR_TEST);
    }
    GLboolean all = state.color_write_mask ? GL_TRUE : GL_FALSE;
    glColorMask(all, all, all, all);
}

// One vertex into the scratch arrays: logical space to screen pixels, GS colours to GL ones.
void PushVertex(const Vertex2D &v, bool textured, float u_scale, float v_scale, const DrawState &state) {
    S().positions.push_back(v.x * S().target_sx);
    S().positions.push_back(v.y * S().target_sy);
    S().positions.push_back(1.0f - v.z); // GS depth 1 near: GL 0 near
    S().uvs.push_back(v.u * u_scale);
    S().uvs.push_back(v.v * v_scale);
    for (int c = 0; c < 3; c++) {
        int value = textured ? v.color[c] * 2 : v.color[c]; // textured: 0x80 is 1.0
        S().colors.push_back(static_cast<uint8_t>(std::min(value, 255)));
    }
    int alpha = (state.blend && state.alpha.c == 2) ? state.alpha.fix : v.color[3];
    S().colors.push_back(static_cast<uint8_t>(std::min(alpha * 2, 255))); // GS alpha 0x80 is 1.0
}

void DrawArrays(GLenum mode, bool textured, const float *positions, const float *uvs, const uint8_t *colors,
                size_t count) {
    if (count == 0) {
        return;
    }
    glEnableClientState(GL_VERTEX_ARRAY);
    glEnableClientState(GL_COLOR_ARRAY);
    glVertexPointer(3, GL_FLOAT, 0, positions);
    glColorPointer(4, GL_UNSIGNED_BYTE, 0, colors);
    if (textured) {
        glEnableClientState(GL_TEXTURE_COORD_ARRAY);
        glTexCoordPointer(2, GL_FLOAT, 0, uvs);
    } else {
        glDisableClientState(GL_TEXTURE_COORD_ARRAY);
        glDisable(GL_TEXTURE_2D);
    }
    glDrawArrays(mode, 0, static_cast<GLsizei>(count));
    S().draws_this_frame++;
}

void DrawScratch(GLenum mode, bool textured) {
    DrawArrays(mode, textured, S().positions.data(), S().uvs.data(), S().colors.data(), S().positions.size() / 3);
}

} // namespace

// --- Lifecycle -------------------------------------------------------------------------------------

std::optional<RenderThreadMode> ParseRenderThreadMode(std::string_view text) {
    std::string lower(text);
    std::ranges::transform(lower, lower.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (lower == "off") {
        return RenderThreadMode::Off;
    }
    if (lower == "lockstep") {
        return RenderThreadMode::Lockstep;
    }
    if (lower == "async") {
        return RenderThreadMode::Async;
    }
    return std::nullopt;
}

void RendererInit(SDL_Window *, const RendererConfig &config) {
    S().config = config;
    S().layout = config.layout;
    S().render_scale = config.render_scale > 0.0f ? config.render_scale
                                                  : std::max(1.0f, std::round(kScreenHeight / config.logical_height));
    S().initialised = true;
    struct stat info {};
    if (stat("ur0:data/libshacccg.suprx", &info) != 0) {
        std::fprintf(stderr, "gfx: ur0:data/libshacccg.suprx is missing; install it with ShaRKBR33D. Drawing nothing.\n");
        return;
    }
    // 8 MB of the legacy vertex pool for client-side arrays; textures over 1 MB go to CDRAM.
    // vglInitExtended returns whether it fell back to a smaller resolution, not whether it worked.
    if (vglInitExtended(8 * 1024 * 1024, kScreenWidth, kScreenHeight, 1 * 1024 * 1024, SCE_GXM_MULTISAMPLE_NONE)) {
        std::fprintf(stderr, "gfx: vitaGL fell back to a smaller resolution than 960x544\n");
    }
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(0, kScreenWidth, kScreenHeight, 0, 0, -1); // pixels, y down; window depth = vertex z in [0, 1]
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    glDisable(GL_CULL_FACE);
    glClearDepth(1.0);
    S().ready = true;
    // The main image is drawn off screen at the letterboxed size, then copied to the screen at present;
    // two of them so the last frame stays readable as kPreviousFrame.
    const uint32_t main_w = static_cast<uint32_t>(std::lround(config.logical_width * FrameScale()));
    for (TextureHandle &canonical : S().canonical) {
        canonical = AddTexture({static_cast<uint32_t>(config.logical_width), static_cast<uint32_t>(config.logical_height),
                                main_w, kScreenHeight, TextureFormat::Rgba8, 1, true, true, false, true});
        S().textures[canonical].is_target = true;
        CreateTargetGl(S().textures[canonical]);
    }
    S().display = AddTexture({static_cast<uint32_t>(config.logical_width), static_cast<uint32_t>(config.logical_height),
                              main_w, kScreenHeight, TextureFormat::Rgba8, 1, true, true, false, true});
    S().textures[S().display].is_target = true;
    CreateTargetGl(S().textures[S().display]);
    std::fprintf(stderr, "gfx: vitaGL ready, logical %.0fx%.0f at scale %.3f\n", config.logical_width,
                 config.logical_height, FrameScale());
}

RendererFeatures ActiveRendererFeatures() { return {0, true, true, true, true, false, false}; }
bool             HeadlessSurfaceAvailable() { return false; }
void             RendererShutdown() { S().initialised = false; }
RenderThreadMode ActiveRenderThreadMode() { return RenderThreadMode::Off; }
bool             OnRenderThread() { return true; }

RenderLease::RenderLease() = default;
RenderLease::~RenderLease() = default;

void SetRenderIdleHook(RenderIdleHook, void *) {}
void WakeRenderThread() {}
void RendererResize() {}
void RendererSuspend() {}
void RendererResume() {}
void SetPresentMode(PresentMode) {}

void         SetFrameTimingEnabled(bool) {}
bool         FrameTimingEnabled() { return false; }
FrameTimings TakeFrameTimings() { return {}; }

void SetAnisotropy(int) {}

bool BeginFrame() {
    TraceFirst("BeginFrame", g_trace_begin_frame);
    S().target = kMainTarget;
    if (S().ready) {
        StartTickImage();
    }
    S().in_frame = true;
    return true;
}

void EndFrame() {
    TraceFirst("EndFrame", g_trace_end_frame);
    PresentImage(Resolve(kMainTarget));
    S().in_frame = false;
}
bool InFrame() { return S().in_frame; }

uint32_t ValidationMessageCount() { return 0; }
// The game checks this to know the renderer is up (texture_registry RendererUp) before making textures.
uint32_t PipelineCount() { return S().ready ? 1 : 0; }
double   PipelineCompileSeconds() { return 0.0; }
float    RenderScale() { return S().render_scale; }
void     SetRenderScale(float scale) { S().render_scale = scale > 0.0f ? scale : 1.0f; }

void        SetFrameLayout(const FrameLayout &layout) { S().layout = layout; }
FrameLayout CurrentFrameLayout() { return S().layout; }

// --- Textures --------------------------------------------------------------------------------------

TextureHandle CreateTexture(const TextureDesc &desc) {
    TraceFirst("CreateTexture", g_trace_create_texture);
    uint32_t      lw = desc.logical_width ? desc.logical_width : desc.width;
    uint32_t      lh = desc.logical_height ? desc.logical_height : desc.height;
    TextureHandle handle = AddTexture({lw, lh, desc.width, desc.height, desc.format, desc.mip_levels, desc.has_alpha,
                                       false, false, false});
    VglTexture   &texture = S().textures[handle];
    texture.indexed = desc.format == TextureFormat::Index8;
    if (texture.indexed) {
        texture.indices.assign(static_cast<size_t>(desc.width) * desc.height, 0);
    }
    if (S().ready) {
        glGenTextures(1, &texture.gl);
        glBindTexture(GL_TEXTURE_2D, texture.gl);
        if (!texture.indexed) {
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, desc.width, desc.height, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        }
    }
    return handle;
}

TextureHandle CreatePalette() {
    TextureHandle handle = AddTexture({256, 1, 256, 1, TextureFormat::Rgba8, 1, true, false, false, false});
    S().textures[handle].is_palette = true;
    return handle;
}

TextureHandle CreateRenderTarget(uint32_t logical_width, uint32_t logical_height, bool has_alpha,
                                 bool share_main_depth, bool frame_target) {
    // Phase 3: real off-screen targets. Until then draws into one are skipped.
    TextureHandle handle = AddTexture(TargetInfo(logical_width, logical_height, has_alpha, share_main_depth, frame_target));
    VglTexture &texture = S().textures[handle];
    texture.is_target = true;
    if (S().ready) {
        CreateTargetGl(texture);
    }
    return handle;
}

TextureHandle NamedRenderTarget(std::string_view name, uint32_t logical_width, uint32_t logical_height,
                                bool has_alpha, bool share_main_depth, bool frame_target) {
    if (auto found = S().named.find(name); found != S().named.end()) {
        return found->second;
    }
    TextureHandle handle = CreateRenderTarget(logical_width, logical_height, has_alpha, share_main_depth, frame_target);
    S().named.emplace(std::string(name), handle);
    return handle;
}

TextureHandle FindNamedRenderTarget(std::string_view name) {
    auto found = S().named.find(name);
    return found == S().named.end() ? kNullTexture : found->second;
}

void DestroyTexture(TextureHandle texture) {
    if (texture == S().canonical[0] || texture == S().canonical[1] || texture == S().display) {
        return;
    }
    if (auto found = S().textures.find(texture); found != S().textures.end()) {
        if (found->second.fbo != 0) {
            if (S().bound_fbo == found->second.fbo) S().bound_fbo = ~0u;
            glDeleteFramebuffers(1, &found->second.fbo);
            glDeleteRenderbuffers(1, &found->second.depth);
        }
        if (found->second.gl != 0) glDeleteTextures(1, &found->second.gl);
    }
    S().textures.erase(texture);
    std::erase_if(S().named, [&](const auto &entry) { return entry.second == texture; });
}

bool UpdateTexture(TextureHandle handle, uint32_t mip, uint32_t x, uint32_t y, uint32_t w, uint32_t h,
                   const void *pixels, uint32_t row_length) {
    auto found = S().textures.find(handle);
    if (found == S().textures.end() || pixels == nullptr || mip != 0) {
        return found != S().textures.end();
    }
    VglTexture &texture = found->second;
    uint32_t    stride = row_length ? row_length : w;
    uint32_t    tw = texture.info.pixel_width;
    if (texture.indexed) {
        const auto *src = static_cast<const uint8_t *>(pixels);
        for (uint32_t row = 0; row < h && y + row < texture.info.pixel_height; row++) {
            std::memcpy(&texture.indices[(y + row) * tw + x], src + static_cast<size_t>(row) * stride,
                        std::min(w, tw - x));
        }
        texture.dirty = true;
        return true;
    }
    if (texture.gl == 0) {
        return true;
    }
    const auto *src = static_cast<const uint32_t *>(pixels);
    if (stride != w) {
        auto &packed = S().rgba_scratch;
        packed.resize(static_cast<size_t>(w) * h);
        for (uint32_t row = 0; row < h; row++) {
            std::memcpy(&packed[static_cast<size_t>(row) * w], src + static_cast<size_t>(row) * stride, w * 4);
        }
        src = packed.data();
    }
    glBindTexture(GL_TEXTURE_2D, texture.gl);
    glTexSubImage2D(GL_TEXTURE_2D, 0, x, y, w, h, GL_RGBA, GL_UNSIGNED_BYTE, src);
    return true;
}

bool UpdateTextureNow(TextureHandle texture, uint32_t mip, uint32_t x, uint32_t y, uint32_t w, uint32_t h,
                      const void *pixels, uint32_t row_length) {
    return UpdateTexture(texture, mip, x, y, w, h, pixels, row_length);
}

bool UpdatePalette(TextureHandle palette, const uint32_t *rgba, uint32_t first, uint32_t count) {
    auto found = S().textures.find(palette);
    if (found == S().textures.end() || rgba == nullptr) {
        return false;
    }
    for (uint32_t i = 0; i < count && first + i < 256; i++) {
        found->second.palette[first + i] = rgba[i];
    }
    found->second.palette_generation++;
    return true;
}

std::optional<TextureInfo> GetTextureInfo(TextureHandle texture) {
    if (texture == kMainTarget || texture == kPreviousFrame) {
        TextureInfo info = TargetInfo(static_cast<uint32_t>(S().config.logical_width),
                                      static_cast<uint32_t>(S().config.logical_height), true, false, true);
        if (VglTexture *image = Resolve(texture)) {
            info.pixel_width = image->info.pixel_width;
            info.pixel_height = image->info.pixel_height;
        }
        return info;
    }
    auto found = S().textures.find(texture);
    if (found == S().textures.end()) {
        return std::nullopt;
    }
    return found->second.info;
}

// Same as Kazarov's (resources.cpp): the PS2's alpha runs 0 to 128.
void ConvertPs2Alpha(uint32_t *rgba, size_t count) {
    auto *bytes = reinterpret_cast<uint8_t *>(rgba);
    for (size_t i = 0; i < count; i++) {
        uint8_t &alpha = bytes[i * 4 + 3];
        alpha = static_cast<uint8_t>(std::min(alpha * 2, 255));
    }
}

// --- Meshes ----------------------------------------------------------------------------------------

MeshHandle CreateMesh(std::span<const Vertex3D> vertices, std::span<const uint32_t> indices) {
    if (vertices.empty() || indices.empty()) {
        return kNullMesh;
    }
    MeshHandle handle = S().next_mesh++;
    auto &mesh = S().meshes[handle];
    mesh.vertices.assign(vertices.begin(), vertices.end());
    mesh.indices.assign(indices.begin(), indices.end());
    return handle;
}

bool UpdateMeshVertices(MeshHandle mesh, uint32_t first, std::span<const Vertex3D> vertices) {
    auto found = S().meshes.find(mesh);
    if (found == S().meshes.end()) {
        return false;
    }
    for (auto &[key, range] : found->second.ranges) {
        if (range.vbo) glDeleteBuffers(1, &range.vbo);
    }
    found->second.ranges.clear();
    auto &stored = found->second.vertices;
    for (size_t i = 0; i < vertices.size() && first + i < stored.size(); i++) {
        stored[first + i] = vertices[i];
    }
    return true;
}
void DestroyMesh(MeshHandle mesh) {
    auto found = S().meshes.find(mesh);
    if (found == S().meshes.end()) return;
    for (auto &[key, range] : found->second.ranges) {
        if (range.vbo) glDeleteBuffers(1, &range.vbo);
    }
    S().meshes.erase(found);
}

MeshTransform IdentityMeshTransform() {
    MeshTransform transform;
    for (float *m : {transform.projection, transform.view, transform.middle, transform.model, transform.local}) {
        std::memcpy(m, kIdentity.data(), sizeof(float) * 16);
    }
    return transform;
}

// The inverse of a matrix whose last row is 0 0 0 1 (column-major, as the game's matrices are).
bool InvertAffineTransform(const float m[16], float inverse[16]) {
    float a = m[0], b = m[4], c = m[8];
    float d = m[1], e = m[5], f = m[9];
    float g = m[2], h = m[6], i = m[10];
    float det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if (!std::isfinite(det) || std::fabs(det) < 1e-12f) {
        return false;
    }
    float r = 1.0f / det;
    float out[16] = {(e * i - f * h) * r, -(d * i - f * g) * r, (d * h - e * g) * r, 0,
                     -(b * i - c * h) * r, (a * i - c * g) * r, -(a * h - b * g) * r, 0,
                     (b * f - c * e) * r, -(a * f - c * d) * r, (a * e - b * d) * r, 0,
                     0, 0, 0, 1};
    float tx = m[12], ty = m[13], tz = m[14];
    out[12] = -(out[0] * tx + out[4] * ty + out[8] * tz);
    out[13] = -(out[1] * tx + out[5] * ty + out[9] * tz);
    out[14] = -(out[2] * tx + out[6] * ty + out[10] * tz);
    std::memcpy(inverse, out, sizeof(out));
    return true;
}

// --- Drawing (all no-ops) --------------------------------------------------------------------------

void ExecDraw2D(Primitive primitive, std::span<const Vertex2D> vertices, const TextureBinding &binding,
                const DrawState &state) {
    if (!S().ready || vertices.empty()) {
        S().skipped_other++;
        return;
    }
    OpenFrameIfNeeded();
    if (!BindCurrentTarget()) {
        S().skipped_target++;
        return;
    }
    float u_scale = 1.0f, v_scale = 1.0f;
    bool  textured = binding.texture != kNullTexture && BindTexture(binding, u_scale, v_scale);
    if (binding.texture != kNullTexture && !textured) {
        S().skipped_texture++;
        return; // a texture that cannot be shown yet (a render target): skip rather than draw a blank quad
    }
    ApplyState(state);
    S().positions.clear();
    S().uvs.clear();
    S().colors.clear();
    GLenum mode = GL_TRIANGLES;
    switch (primitive) {
        case Primitive::Triangles: mode = GL_TRIANGLES; break;
        case Primitive::TriangleStrip: mode = GL_TRIANGLE_STRIP; break;
        case Primitive::TriangleFan: mode = GL_TRIANGLE_FAN; break;
        case Primitive::Lines: mode = GL_LINES; break;
        case Primitive::LineStrip: mode = GL_LINE_STRIP; break;
        case Primitive::Quads: mode = GL_TRIANGLES; break;
    }
    if (primitive == Primitive::Quads) {
        for (size_t q = 0; q + 3 < vertices.size(); q += 4) {
            for (size_t i : {0, 1, 2, 0, 2, 3}) {
                PushVertex(vertices[q + i], textured, u_scale, v_scale, state);
            }
        }
    } else {
        for (const Vertex2D &v : vertices) {
            PushVertex(v, textured, u_scale, v_scale, state);
        }
    }
    DrawScratch(mode, textured);
}
bool DepthPlanesAvailable() { return false; }
void DrawDepthPlanes2D(const DepthPlanes2D &, std::span<const Vertex2D, 4>, const TextureBinding &, const DrawState &) {}
namespace {

constexpr float kModulate = 255.0f / 128.0f;

// The colour a vertex gets, as Kazarov's mesh.vert / mesh_prog0.vert work it out (fog, clip planes,
// point lights and specular left out), in GS units 0..255 where 128 is 1.0.
void MeshColor(const Vertex3D &v, const MeshConstants &mc, float out[4]) {
    float color[3] = {mc.diffuse[0], mc.diffuse[1], mc.diffuse[2]};
    float alpha = mc.diffuse[3];
    if ((mc.flags & kMeshShadow) == 0) {
        if ((mc.flags & kMeshLit) != 0) {
            const float *m = mc.normal_matrix; // three columns of xyz_
            float n[3];
            for (int r = 0; r < 3; r++) n[r] = m[0 + r] * v.normal[0] + m[4 + r] * v.normal[1] + m[8 + r] * v.normal[2];
            float len = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
            if (len > 0) for (float &c : n) c /= len;
            float light[3] = {0, 0, 0};
            for (uint32_t i = 0; i < std::min(mc.light_count, 4u); i++) {
                float d = -(n[0] * mc.light_direction[i][0] + n[1] * mc.light_direction[i][1] + n[2] * mc.light_direction[i][2]);
                d = std::max(d, 0.0f);
                for (int c = 0; c < 3; c++) light[c] += d * mc.light_color[i][c];
            }
            for (int c = 0; c < 3; c++) color[c] = mc.ambient[c] * mc.ambient_material[c] + light[c] * mc.diffuse[c];
        }
        if ((mc.flags & kMeshVertexColor) != 0) {
            for (int c = 0; c < 3; c++) color[c] *= v.color[c] * kModulate;
            alpha *= v.color[3] * kModulate;
        }
    }
    // mesh.vert: v_color = clamp(c / kModulate, 0, 1), so in 0..255 units c / kModulate * 255 = c * 128.
    for (int c = 0; c < 3; c++) out[c] = std::clamp(color[c] / kModulate, 0.0f, 1.0f) * 255.0f;
    out[3] = std::clamp(alpha / kModulate, 0.0f, 1.0f) * 255.0f;
}

void Prog0Color(const Vertex3D &v, const Prog0Constants &p0, uint32_t face, float out[4]) {
    const float *D = p0.diffuse;
    float        color[4];
    const bool   unlit = (p0.flags & kProg0Unlit) != 0 || (face & 0x200u) != 0;
    if (unlit) {
        for (int c = 0; c < 4; c++) color[c] = std::min(p0.object_color[c] * D[c], 255.0f);
    } else {
        const float *W = p0.model_world; // columns
        for (int c = 0; c < 4; c++) color[c] = p0.ambient[c] * D[c];
        for (int l = 0; l < 4; l++) {
            float lw[3] = {p0.light_direction[0][l], p0.light_direction[1][l], p0.light_direction[2][l]};
            float L[3];
            for (int k = 0; k < 3; k++) L[k] = lw[0] * W[k * 4 + 0] + lw[1] * W[k * 4 + 1] + lw[2] * W[k * 4 + 2];
            float len = std::sqrt(L[0] * L[0] + L[1] * L[1] + L[2] * L[2]);
            if (len > 0) for (float &c : L) c /= len;
            float s = std::max(0.0f, L[0] * v.normal[0] + L[1] * v.normal[1] + L[2] * v.normal[2]);
            for (int c = 0; c < 4; c++) color[c] += p0.light_color[l][c] * D[c] * s;
        }
        for (float &c : color) c = std::min(c, 255.0f);
    }
    if ((face & 0x100u) != 0) {
        for (int c = 0; c < 4; c++) {
            float vc = v.color[c] / 255.0f * kModulate;
            color[c] = std::min(color[c] * vc, 255.0f);
        }
    }
    for (int c = 0; c < 4; c++) out[c] = std::clamp(color[c], 0.0f, 255.0f);
}

// A mesh draw: the mvp (Vulkan clip space, y down, reverse z) adjusted for GL and the target
// convention used here (targets y up, so Vulkan's y down lands as is; depth stored as 1 - z).
// --- The mesh shader: mesh.vert / mesh_prog0.vert's colour maths on the GPU --------------------------

const char *kMeshVertexCg = R"(
void main(float3 position, float3 normal, float2 texcoord, float4 color,
          uniform float4 m0, uniform float4 m1, uniform float4 m2, uniform float4 m3,
          uniform float4 n0, uniform float4 n1, uniform float4 n2,
          uniform float4 l0, uniform float4 l1, uniform float4 l2, uniform float4 l3,
          uniform float4 c0, uniform float4 c1, uniform float4 c2, uniform float4 c3,
          uniform float4 base, uniform float4 unlit, uniform float4 params,
          float4 out gl_Position : POSITION, float4 out vcolor : COLOR, float2 out vtex : TEXCOORD0)
{
    gl_Position = m0 * position.x + m1 * position.y + m2 * position.z + m3;
    float4 c = unlit;
    if (params.x > 0.5) {
        float3 n = n0.xyz * normal.x + n1.xyz * normal.y + n2.xyz * normal.z;
        float len = length(n);
        if (len > 0.0) n = n / len;
        c = base;
        c += c0 * max(dot(n, l0.xyz), 0.0);
        c += c1 * max(dot(n, l1.xyz), 0.0);
        c += c2 * max(dot(n, l2.xyz), 0.0);
        c += c3 * max(dot(n, l3.xyz), 0.0);
        c = min(c, params.w);
    }
    if (params.y > 0.5) {
        c = min(c * color * 1.9921875, params.w);
    }
    vcolor = clamp(c * params.z, 0.0, 1.0);
    vtex = texcoord;
}
)";

const char *kMeshFragmentCg = R"(
float4 main(float4 vcolor : COLOR, float2 vtex : TEXCOORD0, uniform sampler2D tex, uniform float4 fparams) : COLOR
{
    float4 c;
    if (fparams.x > 0.5) {
        float4 t = tex2D(tex, vtex);
        c = float4(t.rgb * vcolor.rgb * 1.9921875, t.a * vcolor.a * 1.9921875);
    } else {
        c = float4(vcolor.rgb, vcolor.a * 1.9921875);
    }
    float f = fparams.y;
    float a = c.a;
    float r = fparams.z;
    if (f > 0.5) {
        bool keep = true;
        if (f < 1.5) keep = false;                  // never
        else if (f < 2.5) keep = true;              // always
        else if (f < 3.5) keep = a < r;
        else if (f < 4.5) keep = a <= r;
        else if (f < 5.5) keep = abs(a - r) < 0.004;
        else if (f < 6.5) keep = a >= r;
        else if (f < 7.5) keep = a > r;
        else keep = abs(a - r) >= 0.004;
        if (!keep) discard;
    }
    return c;
}
)";

struct MeshProgram {
    GLuint program = 0;
    GLint  m[4], n[3], l[4], c[4], base, unlit, params, fparams, tex;
    bool   tried = false;
};
MeshProgram g_mesh_program;

bool MeshProgramReady() {
    MeshProgram &p = g_mesh_program;
    if (p.tried) return p.program != 0;
    p.tried = true;
    auto compile = [](GLenum type, const char *source) -> GLuint {
        GLuint shader = glCreateShader(type);
        glShaderSource(shader, 1, &source, nullptr);
        glCompileShader(shader);
        GLint ok = 0;
        glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
        if (!ok) {
            char log[1024] = {};
            glGetShaderInfoLog(shader, sizeof log - 1, nullptr, log);
            std::fprintf(stderr, "gfx: mesh %s shader failed to compile: %s\n", type == GL_CG_VERTEX_SHADER_EXT ? "vertex" : "fragment", log);
            return 0;
        }
        return shader;
    };
    GLuint vs = compile(GL_CG_VERTEX_SHADER_EXT, kMeshVertexCg);
    GLuint fs = compile(GL_CG_FRAGMENT_SHADER_EXT, kMeshFragmentCg);
    if (!vs || !fs) return false;
    p.program = glCreateProgram();
    glAttachShader(p.program, vs);
    glAttachShader(p.program, fs);
    glBindAttribLocation(p.program, 0, "position");
    glBindAttribLocation(p.program, 1, "normal");
    glBindAttribLocation(p.program, 2, "texcoord");
    glBindAttribLocation(p.program, 3, "color");
    glLinkProgram(p.program);
    char name[8];
    for (int i = 0; i < 4; i++) {
        std::snprintf(name, sizeof name, "m%d", i); p.m[i] = glGetUniformLocation(p.program, name);
        std::snprintf(name, sizeof name, "l%d", i); p.l[i] = glGetUniformLocation(p.program, name);
        std::snprintf(name, sizeof name, "c%d", i); p.c[i] = glGetUniformLocation(p.program, name);
        if (i < 3) { std::snprintf(name, sizeof name, "n%d", i); p.n[i] = glGetUniformLocation(p.program, name); }
    }
    p.base = glGetUniformLocation(p.program, "base");
    p.unlit = glGetUniformLocation(p.program, "unlit");
    p.params = glGetUniformLocation(p.program, "params");
    p.fparams = glGetUniformLocation(p.program, "fparams");
    p.tex = glGetUniformLocation(p.program, "tex");
    std::fprintf(stderr, "gfx: mesh shader ready (program %u, m0 %d base %d fparams %d)\n", p.program, p.m[0], p.base,
                 p.fparams);
    return true;
}

// Draws a mesh with the shader; vertices is the expanded (unindexed) list, or a VBO when vbo != 0.
void DrawMeshGpu(const Vertex3D *vertices, size_t count, GLuint vbo, const float projection[16], const MeshConstants &mc,
                 const Prog0Constants *p0, uint32_t face, bool textured, const DrawState &state) {
    MeshProgram &p = g_mesh_program;
    glUseProgram(p.program);
    for (int i = 0; i < 4; i++) glUniform4fv(p.m[i], 1, projection + i * 4);
    float zero[4] = {0, 0, 0, 0};
    float params[4] = {0, 0, 0, 0}; // lit, vertex colour, output scale, cap
    if (p0 == nullptr) {
        for (int i = 0; i < 3; i++) {
            float column[4] = {mc.normal_matrix[i * 4], mc.normal_matrix[i * 4 + 1], mc.normal_matrix[i * 4 + 2], 0};
            glUniform4fv(p.n[i], 1, column);
        }
        const bool shadow = (mc.flags & kMeshShadow) != 0;
        const bool lit = !shadow && (mc.flags & kMeshLit) != 0;
        for (int i = 0; i < 4; i++) {
            const bool on = lit && static_cast<uint32_t>(i) < mc.light_count;
            float dir[4] = {-mc.light_direction[i][0], -mc.light_direction[i][1], -mc.light_direction[i][2], 0};
            float col[4] = {mc.light_color[i][0] * mc.diffuse[0], mc.light_color[i][1] * mc.diffuse[1],
                            mc.light_color[i][2] * mc.diffuse[2], 0};
            glUniform4fv(p.l[i], 1, dir);
            glUniform4fv(p.c[i], 1, on ? col : zero);
        }
        float base[4] = {mc.ambient[0] * mc.ambient_material[0], mc.ambient[1] * mc.ambient_material[1],
                         mc.ambient[2] * mc.ambient_material[2], mc.diffuse[3]};
        glUniform4fv(p.base, 1, base);
        glUniform4fv(p.unlit, 1, mc.diffuse);
        params[0] = lit ? 1.0f : 0.0f;
        params[1] = !shadow && (mc.flags & kMeshVertexColor) != 0 ? 1.0f : 0.0f;
        params[2] = 1.0f / kModulate;
        params[3] = 1.0e30f;
    } else {
        // prog0: lights into model space here, once per draw; normals are used as they are.
        static const float identity[3][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}};
        for (int i = 0; i < 3; i++) glUniform4fv(p.n[i], 1, identity[i]);
        const float *W = p0->model_world;
        const float *D = p0->diffuse;
        const bool   unlit = (p0->flags & kProg0Unlit) != 0 || (face & 0x200u) != 0;
        for (int l = 0; l < 4; l++) {
            float lw[3] = {p0->light_direction[0][l], p0->light_direction[1][l], p0->light_direction[2][l]};
            float L[4] = {0, 0, 0, 0};
            for (int k = 0; k < 3; k++) L[k] = lw[0] * W[k * 4 + 0] + lw[1] * W[k * 4 + 1] + lw[2] * W[k * 4 + 2];
            float len = std::sqrt(L[0] * L[0] + L[1] * L[1] + L[2] * L[2]);
            if (len > 0) for (int k = 0; k < 3; k++) L[k] /= len;
            float col[4];
            for (int c = 0; c < 4; c++) col[c] = p0->light_color[l][c] * D[c];
            glUniform4fv(p.l[l], 1, L);
            glUniform4fv(p.c[l], 1, col);
        }
        float base[4], flat[4];
        for (int c = 0; c < 4; c++) {
            base[c] = p0->ambient[c] * D[c];
            flat[c] = std::min(p0->object_color[c] * D[c], 255.0f);
        }
        glUniform4fv(p.base, 1, base);
        glUniform4fv(p.unlit, 1, flat);
        params[0] = unlit ? 0.0f : 1.0f;
        params[1] = (face & 0x100u) != 0 ? 1.0f : 0.0f;
        params[2] = 1.0f / 255.0f;
        params[3] = 255.0f;
    }
    glUniform4fv(p.params, 1, params);
    static constexpr float kFuncCode[] = {1, 2, 3, 4, 5, 6, 7, 8}; // AlphaFunc order, as kFuncs
    float fparams[4] = {textured ? 1.0f : 0.0f, 0.0f, 0.0f, 0.0f};
    if (state.alpha_test && state.alpha_func != AlphaFunc::Always) {
        fparams[1] = kFuncCode[static_cast<int>(state.alpha_func)];
        fparams[2] = state.alpha_ref / 128.0f;
    }
    glUniform4fv(p.fparams, 1, fparams);
    glDisable(GL_ALPHA_TEST);
    const auto *base_pointer = reinterpret_cast<const uint8_t *>(vbo ? nullptr : vertices);
    if (vbo) glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glEnableVertexAttribArray(0);
    glEnableVertexAttribArray(1);
    glEnableVertexAttribArray(2);
    glEnableVertexAttribArray(3);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex3D), base_pointer + offsetof(Vertex3D, position));
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex3D), base_pointer + offsetof(Vertex3D, normal));
    glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, sizeof(Vertex3D), base_pointer + offsetof(Vertex3D, uv));
    glVertexAttribPointer(3, 4, GL_UNSIGNED_BYTE, GL_TRUE, sizeof(Vertex3D), base_pointer + offsetof(Vertex3D, color));
    glDrawArrays(GL_TRIANGLES, 0, static_cast<GLsizei>(count));
    glDisableVertexAttribArray(0);
    glDisableVertexAttribArray(1);
    glDisableVertexAttribArray(2);
    glDisableVertexAttribArray(3);
    if (vbo) glBindBuffer(GL_ARRAY_BUFFER, 0);
    glUseProgram(0);
    S().draws_this_frame++;
}

uint64_t HashBytes(uint64_t h, const void *data, size_t size) {
    const auto *bytes = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < size; i++) h = (h ^ bytes[i]) * 1099511628211ull;
    return h;
}

// What a mesh draw's colours depend on (not the mvp, which moves with the camera).
uint64_t ColorKey(const MeshConstants &mc, const Prog0Constants *p0, uint32_t face, bool textured) {
    uint64_t h = 1469598103934665603ull;
    h = HashBytes(h, mc.normal_matrix, sizeof mc.normal_matrix);
    h = HashBytes(h, mc.light_direction, sizeof mc.light_direction + sizeof mc.light_color + sizeof mc.ambient +
                                             sizeof mc.diffuse + sizeof mc.ambient_material);
    h = HashBytes(h, &mc.flags, sizeof mc.flags + sizeof mc.light_count);
    if (p0 != nullptr) {
        h = HashBytes(h, p0->model_world, sizeof p0->model_world);
        h = HashBytes(h, p0->light_direction, sizeof p0->light_direction + sizeof p0->light_color + sizeof p0->ambient +
                                                  sizeof p0->object_color);
        h = HashBytes(h, p0->diffuse, sizeof p0->diffuse);
        h = HashBytes(h, &p0->flags, sizeof p0->flags);
        h = HashBytes(h, &face, sizeof face);
    }
    h = HashBytes(h, &textured, sizeof textured);
    return h | 1;
}

void ExecMesh(const Vertex3D *vertices, size_t vertex_count, const uint32_t *indices, uint32_t first, uint32_t count,
              const MeshConstants &mc, const Prog0Constants *p0, const TextureBinding &binding, const DrawState &state,
              VglState::MeshRange *range = nullptr) {
    if (!S().ready || count == 0 || !BindCurrentTarget()) {
        return;
    }
    if (p0 != nullptr && (p0->flags & kProg0Skinned) != 0) {
        S().skinned_skipped++;
        return;
    }
    float u_scale = 1.0f, v_scale = 1.0f;
    bool  textured = binding.texture != kNullTexture && BindTexture(binding, u_scale, v_scale);
    if (binding.texture != kNullTexture && !textured) {
        S().skipped_texture++;
        return;
    }
    ApplyState(state);
    float projection[16];
    std::memcpy(projection, mc.mvp, sizeof projection);
    for (int c = 0; c < 4; c++) projection[c * 4 + 2] = mc.mvp[c * 4 + 3] - 2.0f * mc.mvp[c * 4 + 2];
    if (MeshProgramReady()) {
        const uint64_t gpu_start = sceKernelGetProcessTimeWide();
        GLuint vbo = 0;
        const Vertex3D *expanded = nullptr;
        size_t expanded_count = 0;
        static std::vector<Vertex3D> scratch;
        std::vector<Vertex3D> *list = range != nullptr ? &range->expanded : &scratch;
        if (range == nullptr || (list->empty() && range->vbo == 0)) {
            list->clear();
            list->reserve(count);
            for (uint32_t i = first; i < first + count; i++) {
                const uint32_t index = indices != nullptr ? indices[i] : i;
                if (index < vertex_count) list->push_back(vertices[index]);
            }
            S().prof_mesh_vertices += count;
        }
        if (range != nullptr) {
            if (range->vbo == 0 && !list->empty()) {
                glGenBuffers(1, &range->vbo);
                glBindBuffer(GL_ARRAY_BUFFER, range->vbo);
                glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizei>(list->size() * sizeof(Vertex3D)), list->data(),
                             GL_STATIC_DRAW);
                glBindBuffer(GL_ARRAY_BUFFER, 0);
                range->color_key = list->size(); // vertex count, kept for drawing
                list->clear();
                list->shrink_to_fit();
            }
            vbo = range->vbo;
            expanded_count = static_cast<size_t>(range->color_key);
        } else {
            expanded = list->data();
            expanded_count = list->size();
        }
        S().prof_mesh_cpu_us += sceKernelGetProcessTimeWide() - gpu_start;
        DrawMeshGpu(expanded, expanded_count, vbo, projection, mc, p0, state.prog0_face, textured, state);
        if (p0 != nullptr) S().prog0_draws++; else S().mesh_draws++;
        return;
    }
    const uint64_t cpu_start = sceKernelGetProcessTimeWide();
    std::vector<float>   *positions = &S().positions, *uvs = &S().uvs;
    std::vector<uint8_t> *colors = &S().colors;
    bool build_geometry = true, build_colors = true;
    uint64_t key = 0;
    if (range != nullptr) {
        positions = &range->positions;
        uvs = &range->uvs;
        colors = &range->colors;
        build_geometry = positions->empty();
        key = ColorKey(mc, p0, state.prog0_face, textured);
        build_colors = build_geometry || range->color_key != key;
        if (build_colors) S().prof_color_misses++; else S().prof_color_hits++;
    }
    if (build_geometry) {
        positions->clear();
        uvs->clear();
        positions->reserve(count * 3);
        uvs->reserve(count * 2);
    }
    if (build_colors) {
        colors->clear();
        colors->reserve(count * 4);
        S().prof_mesh_vertices += count;
    }
    if (build_geometry || build_colors) {
        for (uint32_t i = first; i < first + count; i++) {
            const uint32_t index = indices != nullptr ? indices[i] : i;
            if (index >= vertex_count) continue;
            const Vertex3D &v = vertices[index];
            if (build_geometry) {
                positions->insert(positions->end(), {v.position[0], v.position[1], v.position[2]});
                uvs->insert(uvs->end(), {v.uv[0], v.uv[1]});
            }
            if (build_colors) {
                float color[4];
                if (p0 != nullptr) Prog0Color(v, *p0, state.prog0_face, color);
                else MeshColor(v, mc, color);
                for (int c = 0; c < 4; c++) {
                    // Textured: the GS modulates by colour / 128.
                    float value = textured || c == 3 ? color[c] * 2.0f : color[c];
                    colors->push_back(static_cast<uint8_t>(std::min(value, 255.0f)));
                }
            }
        }
    }
    if (range != nullptr) range->color_key = key;
    S().prof_mesh_cpu_us += sceKernelGetProcessTimeWide() - cpu_start;
    glMatrixMode(GL_PROJECTION);
    glPushMatrix();
    glLoadMatrixf(projection);
    glMatrixMode(GL_MODELVIEW);
    DrawArrays(GL_TRIANGLES, textured, positions->data(), uvs->data(), colors->data(), positions->size() / 3);
    glMatrixMode(GL_PROJECTION);
    glPopMatrix();
    glMatrixMode(GL_MODELVIEW);
    if (p0 != nullptr) S().prog0_draws++; else S().mesh_draws++;
}

void ExecMeshHandle(MeshHandle mesh, uint32_t first, uint32_t count, const MeshConstants &mc, const Prog0Constants *p0,
                    const TextureBinding &binding, const DrawState &state) {
    auto found = S().meshes.find(mesh);
    if (found == S().meshes.end()) {
        return;
    }
    auto &data = found->second;
    if (first + count > data.indices.size()) {
        count = data.indices.size() > first ? static_cast<uint32_t>(data.indices.size() - first) : 0;
    }
    auto &range = found->second.ranges[static_cast<uint64_t>(first) << 32 | count];
    ExecMesh(data.vertices.data(), data.vertices.size(), data.indices.data(), first, count, mc, p0, binding, state,
             &range);
}

} // namespace

// --- Targets and spaces ----------------------------------------------------------------------------

float LogicalWidth() { return S().config.logical_width; }
float LogicalHeight() { return S().config.logical_height; }
LogicalRect LogicalFrame() { return {0.0f, 0.0f, S().config.logical_width, S().config.logical_height}; }
LogicalRect LogicalFrame(TextureHandle) { return LogicalFrame(); }

void          SetRenderTarget(TextureHandle target) { S().target = target; }
TextureHandle CurrentRenderTarget() { return S().target; }

LogicalMapping GetLogicalMapping(TextureHandle target) {
    if (target == kMainTarget || target == kPreviousFrame) {
        // The 4:3 logical frame letterboxed in the Vita's 960x544 screen.
        return {FrameScale(), FrameScale(), FrameOffsetX(), 0.0f, kScreenWidth, kScreenHeight};
    }
    auto info = GetTextureInfo(target);
    float scale = S().render_scale;
    return {scale, scale, 0.0f, 0.0f, info ? info->pixel_width : 0u, info ? info->pixel_height : 0u};
}

bool CanCopyMainDepth(TextureHandle) { return false; }
bool CopyMainDepthToTarget(const LogicalRect &) { return false; }
LogicalMapping GetUiMapping(TextureHandle target) { return GetLogicalMapping(target); }
void     SetUiAnchor(const UiAnchor &anchor) { S().anchor = anchor; }
UiAnchor CurrentUiAnchor() { return S().anchor; }
LogicalRect VisibleLogicalRect(TextureHandle) { return LogicalFrame(); }

void ExecClear(bool clear_color, const uint8_t color[4], bool clear_depth, float depth, const LogicalRect *rect) {
    if (!S().ready) {
        return;
    }
    OpenFrameIfNeeded();
    if (!BindCurrentTarget()) {
        return;
    }
    if (rect != nullptr && std::isfinite(rect->w) && std::isfinite(rect->h)) {
        const float sx = S().target_sx, sy = S().target_sy;
        int x = static_cast<int>(rect->x * sx), y = static_cast<int>(rect->y * sy);
        int w = static_cast<int>(std::ceil(rect->w * sx)), h = static_cast<int>(std::ceil(rect->h * sy));
        glEnable(GL_SCISSOR_TEST);
        glScissor(x, y, std::max(0, w), std::max(0, h));
    } else {
        glDisable(GL_SCISSOR_TEST);
    }
    GLbitfield bits = 0;
    if (clear_color && color != nullptr) {
        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        glClearColor(color[0] / 255.0f, color[1] / 255.0f, color[2] / 255.0f, 1.0f);
        bits |= GL_COLOR_BUFFER_BIT;
    }
    if (clear_depth) {
        glDepthMask(GL_TRUE);
        glClearDepth(1.0 - depth); // GS depth 1 near: GL 0 near
        bits |= GL_DEPTH_BUFFER_BIT;
    }
    if (bits) {
        glClear(bits);
    }
    glDisable(GL_SCISSOR_TEST);
}
void ClearStencil(uint8_t, const LogicalRect *) {}
bool ExecBlit(TextureHandle src, Rect src_rect, TextureHandle dst, Rect dst_rect, Filter filter) {
    if (!S().ready) {
        return false;
    }
    VglTexture *from = Resolve(src), *to = Resolve(dst);
    if (from == nullptr || to == nullptr || from == to || from->gl == 0 || to->fbo == 0) {
        return false;
    }
    if (src == kMainTarget || dst == kMainTarget) {
        OpenFrameIfNeeded();
    }
    if (from->indexed) {
        return false;
    }
    BindTarget(to);
    glBindTexture(GL_TEXTURE_2D, from->gl);
    GLint gl_filter = filter == Filter::Linear ? GL_LINEAR : GL_NEAREST;
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, gl_filter);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, gl_filter);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    DrawTexturedQuad(dst_rect.x, dst_rect.y, dst_rect.w, dst_rect.h, src_rect.x, src_rect.y, src_rect.w, src_rect.h,
                     static_cast<float>(from->info.width), static_cast<float>(from->info.height));
    return true;
}
bool ExecSnapshot(TextureHandle dst) {
    VglTexture *to = Resolve(dst);
    if (to == nullptr) {
        return false;
    }
    const int32_t w = static_cast<int32_t>(S().config.logical_width), h = static_cast<int32_t>(S().config.logical_height);
    return ExecBlit(kMainTarget, {0, 0, w, h}, dst,
                    {0, 0, static_cast<int32_t>(to->info.width), static_cast<int32_t>(to->info.height)}, Filter::Linear);
}

// --- Recording -------------------------------------------------------------------------------------
// The game records a tick as a display list, renders it once as the tick's image (canonical) and
// then presents display renders of it, which can add overlay lists (the host's menus) that are
// recorded once and drawn on many frames. So calls made while recording are stored, and run when
// a list is rendered.

namespace {

struct Command {
    enum class Kind { Draw, Clear, Blit, Snapshot, Mesh } kind;
    TextureHandle              target = kMainTarget;
    Primitive                  primitive = Primitive::Triangles;
    std::vector<Vertex2D>      vertices;
    TextureBinding             binding{};
    DrawState                  state{};
    bool                       clear_color = false, clear_depth = false, has_rect = false;
    uint8_t                    color[4] = {};
    float                      depth = 0.0f;
    LogicalRect                rect{};
    TextureHandle              src = kNullTexture, dst = kNullTexture;
    Rect                       src_rect{}, dst_rect{};
    Filter                     filter = Filter::Nearest;
    MeshHandle                 mesh = kNullMesh; // or immediate vertices / indices
    uint32_t                   first = 0, count = 0;
    std::vector<Vertex3D>      mesh_vertices;
    std::vector<uint32_t>      mesh_indices;
    std::shared_ptr<MeshConstants>  mc;
    std::shared_ptr<Prog0Constants> p0;
};

using Commands = std::vector<Command>;
std::unordered_map<const DisplayList *, std::shared_ptr<Commands>> g_lists;
std::shared_ptr<Commands>                                         g_recording;

void DescribeCommand(const Command &c, int index) {
    static const char *kinds[] = {"draw", "clear", "blit", "snapshot", "mesh"};
    std::fprintf(stderr, "cmd %3d %-8s target %lu", index, kinds[static_cast<int>(c.kind)],
                 static_cast<unsigned long>(c.target));
    if (c.kind == Command::Kind::Draw || c.kind == Command::Kind::Mesh) {
        const VglTexture *t = c.binding.texture != kNullTexture ? Resolve(c.binding.texture) : nullptr;
        std::fprintf(stderr, " tex %lu", static_cast<unsigned long>(c.binding.texture));
        if (t) std::fprintf(stderr, "(%ux%u%s%s)", t->info.width, t->info.height, t->indexed ? " i8" : "", t->is_target ? " rt" : "");
        std::fprintf(stderr, " blend %d(%d%d%d%d fix %d) atest %d depth %d/%d cmask %d", c.state.blend, c.state.alpha.a,
                     c.state.alpha.b, c.state.alpha.c, c.state.alpha.d, c.state.alpha.fix, c.state.alpha_test,
                     static_cast<int>(c.state.depth_test), c.state.depth_write, c.state.color_write_mask);
    }
    if (c.kind == Command::Kind::Draw && !c.vertices.empty()) {
        const Vertex2D &v = c.vertices[0];
        std::fprintf(stderr, " n %u prim %d v0 (%.1f %.1f %.3f) uv (%.1f %.1f) rgba %d %d %d %d", (unsigned)c.vertices.size(),
                     static_cast<int>(c.primitive), v.x, v.y, v.z, v.u, v.v, v.color[0], v.color[1], v.color[2], v.color[3]);
    }
    if (c.kind == Command::Kind::Mesh) {
        const Vertex3D *v = nullptr;
        if (c.mesh != kNullMesh) {
            auto found = S().meshes.find(c.mesh);
            if (found != S().meshes.end() && !found->second.indices.empty() && c.first < found->second.indices.size())
                v = &found->second.vertices[found->second.indices[c.first]];
        } else if (!c.mesh_vertices.empty()) {
            v = &c.mesh_vertices[0];
        }
        std::fprintf(stderr, " mesh %lu n %u flags %#x", static_cast<unsigned long>(c.mesh), c.count, c.mc->flags);
        if (v) {
            const float *m = c.mc->mvp;
            float clip[4];
            for (int r = 0; r < 4; r++) clip[r] = m[r] * v->position[0] + m[4 + r] * v->position[1] + m[8 + r] * v->position[2] + m[12 + r];
            float col[4];
            MeshColor(*v, *c.mc, col);
            std::fprintf(stderr, " clip (%.2f %.2f %.3f %.2f) uv (%.2f %.2f) vc %d %d %d %d -> col %.0f %.0f %.0f %.0f diff %.0f %.0f %.0f %.0f",
                         clip[0], clip[1], clip[2], clip[3], v->uv[0], v->uv[1], v->color[0], v->color[1], v->color[2],
                         v->color[3], col[0], col[1], col[2], col[3], c.mc->diffuse[0], c.mc->diffuse[1], c.mc->diffuse[2],
                         c.mc->diffuse[3]);
        }
    }
    if (c.kind == Command::Kind::Clear) {
        std::fprintf(stderr, " color %d (%d %d %d %d) depth %d %.3f rect %d", c.clear_color, c.color[0], c.color[1],
                     c.color[2], c.color[3], c.clear_depth, c.depth, c.has_rect);
    }
    if (c.kind == Command::Kind::Blit || c.kind == Command::Kind::Snapshot) {
        std::fprintf(stderr, " src %lu (%d %d %d %d) dst %lu (%d %d %d %d)", static_cast<unsigned long>(c.src), c.src_rect.x,
                     c.src_rect.y, c.src_rect.w, c.src_rect.h, static_cast<unsigned long>(c.dst), c.dst_rect.x, c.dst_rect.y,
                     c.dst_rect.w, c.dst_rect.h);
    }
    std::fprintf(stderr, "\n");
}

int g_canonical_renders = 0;

void Run(const Commands &commands, bool draws_on_main_only) {
    const TextureHandle saved = S().target;
    for (const Command &c : commands) {
        if (draws_on_main_only && (c.kind != Command::Kind::Draw && c.kind != Command::Kind::Clear)) continue;
        if (draws_on_main_only && c.target != kMainTarget) continue;
        S().target = c.target;
        switch (c.kind) {
            case Command::Kind::Draw: ExecDraw2D(c.primitive, c.vertices, c.binding, c.state); break;
            case Command::Kind::Clear:
                ExecClear(c.clear_color, c.color, c.clear_depth, c.depth, c.has_rect ? &c.rect : nullptr);
                break;
            case Command::Kind::Blit: ExecBlit(c.src, c.src_rect, c.dst, c.dst_rect, c.filter); break;
            case Command::Kind::Snapshot: ExecSnapshot(c.dst); break;
            case Command::Kind::Mesh:
                if (c.mesh != kNullMesh) ExecMeshHandle(c.mesh, c.first, c.count, *c.mc, c.p0.get(), c.binding, c.state);
                else ExecMesh(c.mesh_vertices.data(), c.mesh_vertices.size(), c.mesh_indices.data(), 0,
                              static_cast<uint32_t>(c.mesh_indices.size()), *c.mc, c.p0.get(), c.binding, c.state);
                break;
        }
    }
    S().target = saved;
}

} // namespace

void Draw2D(Primitive primitive, std::span<const Vertex2D> vertices, const TextureBinding &binding,
            const DrawState &state, const Presentation2D *) {
    TraceFirst("Draw2D", g_trace_draw2d, DrawingToScreen() ? "(main)" : "(render target)");
    if (g_recording) {
        Command &c = g_recording->emplace_back(Command{Command::Kind::Draw});
        c.target = S().target;
        c.primitive = primitive;
        c.vertices.assign(vertices.begin(), vertices.end());
        c.binding = binding;
        c.state = state;
        return;
    }
    ExecDraw2D(primitive, vertices, binding, state);
}

void Clear(bool clear_color, const uint8_t color[4], bool clear_depth, float depth, const LogicalRect *rect,
           const LogicalRect *) {
    TraceFirst("Clear", g_trace_clear);
    if (g_recording) {
        Command &c = g_recording->emplace_back(Command{Command::Kind::Clear});
        c.target = S().target;
        c.clear_color = clear_color && color != nullptr;
        if (c.clear_color) std::memcpy(c.color, color, 4);
        c.clear_depth = clear_depth;
        c.depth = depth;
        c.has_rect = rect != nullptr;
        if (rect) c.rect = *rect;
        return;
    }
    ExecClear(clear_color, color, clear_depth, depth, rect);
}

bool BlitTexture(TextureHandle src, Rect src_rect, TextureHandle dst, Rect dst_rect, Filter filter) {
    if (g_recording) {
        Command &c = g_recording->emplace_back(Command{Command::Kind::Blit});
        c.target = S().target;
        c.src = src;
        c.dst = dst;
        c.src_rect = src_rect;
        c.dst_rect = dst_rect;
        c.filter = filter;
        return true;
    }
    return ExecBlit(src, src_rect, dst, dst_rect, filter);
}

bool CopyTexture(TextureHandle src, Rect src_rect, TextureHandle dst, int32_t dst_x, int32_t dst_y) {
    return BlitTexture(src, src_rect, dst, {dst_x, dst_y, src_rect.w, src_rect.h}, Filter::Nearest);
}

void RecordOrRunMesh(MeshHandle mesh, uint32_t first, uint32_t count, std::span<const Vertex3D> vertices,
                     std::span<const uint32_t> indices, const MeshConstants &mc, const Prog0Constants *p0,
                     const TextureBinding &binding, const DrawState &state) {
    if (!g_recording) {
        if (mesh != kNullMesh) ExecMeshHandle(mesh, first, count, mc, p0, binding, state);
        else ExecMesh(vertices.data(), vertices.size(), indices.data(), 0, static_cast<uint32_t>(indices.size()), mc, p0,
                      binding, state);
        return;
    }
    Command &c = g_recording->emplace_back(Command{Command::Kind::Mesh});
    c.target = S().target;
    c.mesh = mesh;
    c.first = first;
    c.count = count;
    if (mesh == kNullMesh) {
        c.mesh_vertices.assign(vertices.begin(), vertices.end());
        c.mesh_indices.assign(indices.begin(), indices.end());
    }
    c.mc = std::make_shared<MeshConstants>(mc);
    if (p0 != nullptr) c.p0 = std::make_shared<Prog0Constants>(*p0);
    c.binding = binding;
    c.state = state;
}

void DrawMesh(MeshHandle mesh, uint32_t first, uint32_t count, const MeshConstants &mc, const TextureBinding &binding,
              const DrawState &state, const MeshTransform *) {
    RecordOrRunMesh(mesh, first, count, {}, {}, mc, nullptr, binding, state);
}
void DrawMeshImmediate(std::span<const Vertex3D> vertices, std::span<const uint32_t> indices, const MeshConstants &mc,
                       const TextureBinding &binding, const DrawState &state, const MeshTransform *) {
    RecordOrRunMesh(kNullMesh, 0, 0, vertices, indices, mc, nullptr, binding, state);
}
void DrawMeshProg0(MeshHandle mesh, uint32_t first, uint32_t count, const MeshConstants &mc, const Prog0Constants &p0,
                   const TextureBinding &binding, const DrawState &state, const MeshTransform *, const Prog0Palette *) {
    RecordOrRunMesh(mesh, first, count, {}, {}, mc, &p0, binding, state);
}
void DrawMeshImmediateProg0(std::span<const Vertex3D> vertices, std::span<const uint32_t> indices,
                            const MeshConstants &mc, const Prog0Constants &p0, const TextureBinding &binding,
                            const DrawState &state, const MeshTransform *, const Prog0Palette *) {
    RecordOrRunMesh(kNullMesh, 0, 0, vertices, indices, mc, &p0, binding, state);
}

bool SnapshotFrame(TextureHandle dst) {
    if (g_recording) {
        Command &c = g_recording->emplace_back(Command{Command::Kind::Snapshot});
        c.target = S().target;
        c.dst = dst;
        return true;
    }
    return ExecSnapshot(dst);
}
void ReadDepth(uint32_t, float, float, float, float) {}
std::optional<float> DepthResult(uint32_t) { return std::nullopt; }
bool ReadbackFrame(std::vector<uint8_t> &, uint32_t &, uint32_t &) { return false; }
bool ReadbackTexture(TextureHandle, std::vector<uint8_t> &, uint32_t &, uint32_t &) { return false; }
bool WritePng(const std::filesystem::path &, const uint8_t *, uint32_t, uint32_t) { return false; }

// --- Display lists and interpolation ---------------------------------------------------------------

// Nothing is recorded, so a list's containers keep the default memory resource.
DisplayList::DisplayList() = default;
DisplayList::~DisplayList() = default;

void SetInterpKey(InterpKey key, bool no_interpolation, float, bool) {
    S().interp_key = key;
    S().no_interpolation = no_interpolation;
}
InterpKey CurrentInterpKey() { return S().interp_key; }
bool      CurrentNoInterpolation() { return S().no_interpolation; }
void      SetInterp2D(Interp2D interpolation) { S().interp_2d = interpolation; }
Interp2D  CurrentInterp2D() { return S().interp_2d; }

void BeginRecording(RecordingKind) {
    TraceFirst("BeginRecording", g_trace_begin_recording);
    S().recording = true;
    S().target = kMainTarget;
    g_recording = std::make_shared<Commands>();
}

DisplayListRef EndRecording() {
    TraceFirst("EndRecording", g_trace_end_recording);
    S().recording = false;
    auto *list = new DisplayList();
    g_lists[list] = std::move(g_recording);
    g_recording.reset();
    return DisplayListRef(list, [](const DisplayList *gone) {
        g_lists.erase(gone);
        delete gone;
    });
}

bool Recording() { return S().recording; }
void CutInterpolation() {}
void CutCameraInterpolation() {}

bool RenderList(const DisplayList &list, float, const RenderOptions &options) {
    TraceFirst("RenderList", g_trace_render_list,
               options.canonical ? "(canonical)" : options.present ? "(display, present)" : "(display)");
    if (!S().ready || S().in_frame) {
        return false;
    }
    auto found = g_lists.find(&list);
    if (found == g_lists.end()) {
        return false;
    }
    if (options.canonical) {
        const uint64_t canonical_start = sceKernelGetProcessTimeWide();
        StartTickImage();
        Run(*found->second, false);
        S().prof_canonical_us += sceKernelGetProcessTimeWide() - canonical_start;
        ++g_canonical_renders;
        if (g_canonical_renders == 600) {
            std::fprintf(stderr, "gfx: tick %d, %u commands:\n", g_canonical_renders,
                         static_cast<unsigned>(found->second->size()));
            int index = 0;
            for (const Command &c : *found->second) {
                if (index < 400) DescribeCommand(c, index);
                index++;
            }
            char name[32];
            std::snprintf(name, sizeof name, "shot%d_main", g_canonical_renders);
            DumpTarget(Resolve(kMainTarget), name);
            for (const auto &[target_name, handle] : S().named) {
                std::snprintf(name, sizeof name, "shot%d_rt%lu", g_canonical_renders, static_cast<unsigned long>(handle));
                std::fprintf(stderr, "gfx: target %lu is \"%s\"\n", static_cast<unsigned long>(handle), target_name.c_str());
                DumpTarget(Resolve(handle), name);
            }
        }
        return true;
    }
    // A display render: the tick image, with a host list or overlay drawn over it on a copy.
    const Commands *over = nullptr;
    if (options.host) {
        over = found->second.get();
    } else if (options.overlay != nullptr) {
        if (auto overlay = g_lists.find(options.overlay); overlay != g_lists.end()) over = overlay->second.get();
    }
    VglTexture *image = Resolve(kMainTarget);
    if (over != nullptr && !over->empty()) {
        const int32_t w = static_cast<int32_t>(S().config.logical_width), h = static_cast<int32_t>(S().config.logical_height);
        ExecBlit(kMainTarget, {0, 0, w, h}, S().display, {0, 0, w, h}, Filter::Nearest);
        S().main_override = S().display;
        Run(*over, true);
        S().main_override = kNullTexture;
        image = Resolve(S().display);
    }
    if (options.present) {
        PresentImage(image);
    }
    return true;
}

bool PresentCanonical() {
    TraceFirst("PresentCanonical", g_trace_present_canonical);
    PresentImage(Resolve(kMainTarget));
    return true;
}
DisplayListStats ListStats(const DisplayList &) { return {}; }

} // namespace gfx
