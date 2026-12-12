#include "gles3_backend.h"

#include <android/log.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <unistd.h>

#include "bs1_filelog.h"
#define GLESLOG(...) BS1_GLES_LOG_IMPL(ANDROID_LOG_INFO, __VA_ARGS__)
#define GLESERR(...) BS1_GLES_LOG_IMPL(ANDROID_LOG_ERROR, __VA_ARGS__)

namespace {
std::atomic<uint64_t> g_android_custom_present_count{0};
}

extern "C" __attribute__((visibility("default"))) uint64_t rex_android_get_custom_present_count() {
  return g_android_custom_present_count.load(std::memory_order_relaxed);
}

namespace bs1::renderer::gles3 {

namespace {

constexpr uint32_t kPhysicalMask = 0x1FFFFFFFu;
constexpr GLenum kGlLowerLeftExt = 0x8CA1;
constexpr GLenum kGlZeroToOneExt = 0x935F;
constexpr GLenum kGlDepthClampExt = 0x864F;
constexpr GLbitfield kGlMapPersistentBitExt = 0x0040u;
constexpr GLbitfield kGlMapCoherentBitExt = 0x0080u;

// Xenos register indices matching render_state.h:
constexpr uint32_t kRegSurfaceInfo = 0x2000;
constexpr uint32_t kRegColorInfo0 = 0x2001;
constexpr uint32_t kRegDepthInfo = 0x2002;
constexpr uint32_t kRegColorInfo1 = 0x2003;
constexpr uint32_t kRegColorInfo2 = 0x2004;
constexpr uint32_t kRegColorInfo3 = 0x2005;
constexpr uint32_t kRegWindowOffset = 0x2080;
constexpr uint32_t kRegScissorTopLeft = 0x2081;
constexpr uint32_t kRegScissorBottomRight = 0x2082;
constexpr uint32_t kRegIndexOffset = 0x2102;
constexpr uint32_t kRegResetIndex = 0x2103;
constexpr uint32_t kRegColorMask = 0x2104;
constexpr uint32_t kRegBlendRed = 0x2105;
constexpr uint32_t kRegStencilRefMaskBF = 0x210C;
constexpr uint32_t kRegStencilRefMask = 0x210D;
constexpr uint32_t kRegAlphaReference = 0x210E;
constexpr uint32_t kRegViewportXScale = 0x210F;
constexpr uint32_t kRegProgramControl = 0x2180;
constexpr uint32_t kRegContextMisc = 0x2181;
constexpr uint32_t kRegDepthControl = 0x2200;
constexpr uint32_t kRegBlendControl0 = 0x2201;
constexpr uint32_t kRegColorControl = 0x2202;
constexpr uint32_t kRegClipControl = 0x2204;
constexpr uint32_t kRegSuScModeControl = 0x2205;
constexpr uint32_t kRegVteControl = 0x2206;
constexpr uint32_t kRegModeControl = 0x2208;
constexpr uint32_t kRegBlendControl1 = 0x2209;
constexpr uint32_t kRegBlendControl2 = 0x220A;
constexpr uint32_t kRegBlendControl3 = 0x220B;
constexpr uint32_t kRegVertexControl = 0x2302;
constexpr uint32_t kRegCopyControl = 0x2318;
constexpr uint32_t kRegCopyDestBase = 0x2319;
constexpr uint32_t kRegCopyDestPitch = 0x231A;
constexpr uint32_t kRegCopyDestInfo = 0x231B;
constexpr uint32_t kRegCopyDepthClear = 0x231D;
constexpr uint32_t kRegCopyColorClear = 0x231E;
constexpr uint32_t kRegPolyOffsetFrontScale = 0x2380;
constexpr uint32_t kRegVertexConstants = 0x4000;
constexpr uint32_t kRegPixelConstants = 0x4400;
constexpr uint32_t kRegFetchConstants = 0x4800;
constexpr uint32_t kRegBoolConstants = 0x4900;

inline float RegFloat(const uint32_t* regs, uint32_t idx) {
  float f = 0.0f;
  std::memcpy(&f, &regs[idx], 4);
  return f;
}

inline uint16_t ByteSwap16(uint16_t v) { return static_cast<uint16_t>((v << 8) | (v >> 8)); }
inline uint32_t ByteSwap32(uint32_t v) { return __builtin_bswap32(v); }

GLenum GlCompare(uint32_t f) {
  switch (f & 7u) {
    case 0: return GL_NEVER;
    case 1: return GL_LESS;
    case 2: return GL_EQUAL;
    case 3: return GL_LEQUAL;
    case 4: return GL_GREATER;
    case 5: return GL_NOTEQUAL;
    case 6: return GL_GEQUAL;
    default: return GL_ALWAYS;
  }
}

GLenum GlStencilOp(uint32_t op) {
  switch (op & 7u) {
    case 0: return GL_KEEP;
    case 1: return GL_ZERO;
    case 2: return GL_REPLACE;
    case 3: return GL_INCR;
    case 4: return GL_DECR;
    case 5: return GL_INVERT;
    case 6: return GL_INCR_WRAP;
    case 7: return GL_DECR_WRAP;
    default: return GL_KEEP;
  }
}

GLenum GlBlendFactor(uint32_t f, bool isAlpha) {
  switch (f & 0x1Fu) {
    case 0: return GL_ZERO;
    case 1: return GL_ONE;
    case 4: return GL_SRC_COLOR;
    case 5: return GL_ONE_MINUS_SRC_COLOR;
    case 6: return GL_SRC_ALPHA;
    case 7: return GL_ONE_MINUS_SRC_ALPHA;
    case 8: return GL_DST_COLOR;
    case 9: return GL_ONE_MINUS_DST_COLOR;
    case 10: return GL_DST_ALPHA;
    case 11: return GL_ONE_MINUS_DST_ALPHA;
    case 12: return GL_CONSTANT_COLOR;
    case 13: return GL_ONE_MINUS_CONSTANT_COLOR;
    case 14: return GL_CONSTANT_ALPHA;
    case 15: return GL_ONE_MINUS_CONSTANT_ALPHA;
    case 16: return isAlpha ? GL_ONE : GL_SRC_ALPHA_SATURATE;
    default: return GL_ONE;
  }
}

GLenum GlBlendOp(uint32_t op) {
  switch (op & 7u) {
    case 0: return GL_FUNC_ADD;
    case 1: return GL_FUNC_SUBTRACT;
    case 2: return GL_MIN;
    case 3: return GL_MAX;
    case 4: return GL_FUNC_REVERSE_SUBTRACT;
    default: return GL_FUNC_ADD;
  }
}

}  // namespace

void Gles3Backend::SetSurfaceWindow(ANativeWindow* window) {
  std::lock_guard lock(surfaceMutex_);
  if (pendingWindow_) {
    ANativeWindow_release(pendingWindow_);
    pendingWindow_ = nullptr;
  }
  if (window) {
    ANativeWindow_acquire(window);
    pendingWindow_ = window;
    const int w = ANativeWindow_getWidth(window);
    const int h = ANativeWindow_getHeight(window);
    if (w > 0 && h > 0) {
      surfaceWidth_.store(static_cast<uint32_t>(w), std::memory_order_relaxed);
      surfaceHeight_.store(static_cast<uint32_t>(h), std::memory_order_relaxed);
    }
  }
  windowDirty_ = true;
}

void Gles3Backend::SetSurfaceSize(uint32_t width, uint32_t height) {
  if (width > 0 && height > 0) {
    surfaceWidth_.store(width, std::memory_order_relaxed);
    surfaceHeight_.store(height, std::memory_order_relaxed);
  }
}

void Gles3Backend::ObserveSwapHeight(uint32_t w, uint32_t h) {
  if (w >= 480 && h >= 240 && h <= 1080) {
    observedMainHeight_ = h;
  }
}

bool Gles3Backend::InitEgl() {
  if (eglReady_) return true;

  display_ = eglGetDisplay(EGL_DEFAULT_DISPLAY);
  if (display_ == EGL_NO_DISPLAY) {
    GLESERR("eglGetDisplay failed");
    return false;
  }
  EGLint major = 0, minor = 0;
  if (!eglInitialize(display_, &major, &minor)) {
    GLESERR("eglInitialize failed (0x%x)", eglGetError());
    return false;
  }

  const EGLint cfgAttribs[] = {
      EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
      EGL_SURFACE_TYPE, EGL_WINDOW_BIT | EGL_PBUFFER_BIT,
      EGL_RED_SIZE, 8,
      EGL_GREEN_SIZE, 8,
      EGL_BLUE_SIZE, 8,
      EGL_ALPHA_SIZE, 8,
      EGL_NONE,
  };
  EGLint numConfigs = 0;
  if (!eglChooseConfig(display_, cfgAttribs, &config_, 1, &numConfigs) || numConfigs < 1) {
    GLESERR("eglChooseConfig failed (0x%x)", eglGetError());
    return false;
  }

  constexpr EGLint kEglContextOpenGlNoErrorKhr = 0x31B3;
  const char* eglExts = eglQueryString(display_, EGL_EXTENSIONS);
  const bool hasNoErrorExt =
      eglExts && std::strstr(eglExts, "EGL_KHR_create_context_no_error") != nullptr;
  noErrorContext_ = false;
  context_ = EGL_NO_CONTEXT;
  if (hasNoErrorExt) {
    const EGLint ctxAttribsNoErr[] = {
        EGL_CONTEXT_MAJOR_VERSION, 3,
        EGL_CONTEXT_MINOR_VERSION, 2,
        kEglContextOpenGlNoErrorKhr, EGL_TRUE,
        EGL_NONE,
    };
    context_ = eglCreateContext(display_, config_, EGL_NO_CONTEXT, ctxAttribsNoErr);
    if (context_ != EGL_NO_CONTEXT) {
      noErrorContext_ = true;
    }
  }
  if (context_ == EGL_NO_CONTEXT) {
    const EGLint ctxAttribs[] = {
        EGL_CONTEXT_MAJOR_VERSION, 3,
        EGL_CONTEXT_MINOR_VERSION, 2,
        EGL_NONE,
    };
    context_ = eglCreateContext(display_, config_, EGL_NO_CONTEXT, ctxAttribs);
  }
  if (context_ == EGL_NO_CONTEXT) {
    GLESERR("eglCreateContext(GLES 3.2) failed (0x%x)", eglGetError());
    return false;
  }

  const EGLint pbufAttribs[] = {EGL_WIDTH, 16, EGL_HEIGHT, 16, EGL_NONE};
  pbuffer_ = eglCreatePbufferSurface(display_, config_, pbufAttribs);
  if (pbuffer_ == EGL_NO_SURFACE) {
    GLESERR("eglCreatePbufferSurface failed (0x%x)", eglGetError());
    return false;
  }

  if (!eglMakeCurrent(display_, pbuffer_, pbuffer_, context_)) {
    GLESERR("eglMakeCurrent(pbuffer) failed (0x%x)", eglGetError());
    return false;
  }

  glClipControlExt_ = reinterpret_cast<ClipControlFn>(eglGetProcAddress("glClipControlEXT"));
  glBufferStorageExt_ =
      reinterpret_cast<BufferStorageExtFn>(eglGetProcAddress("glBufferStorageEXT"));
  const char* exts = reinterpret_cast<const char*>(glGetString(GL_EXTENSIONS));
  hasDepthClamp_ = exts && std::strstr(exts, "GL_EXT_depth_clamp") != nullptr;
  hasBufferStorage_ = glBufferStorageExt_ && exts &&
                      std::strstr(exts, "GL_EXT_buffer_storage") != nullptr;
  // Hardware Variable Rate Shading: prefer standard GL_EXT_fragment_shading_rate (with explicit
  // KEEP/KEEP combiner ops so pipeline rate takes effect on Adreno 7xx), fall back to QCOM.
  glShadingRateFn_ = nullptr;
  glShadingRateCombinerOpsExt_ = nullptr;
  lastShadingRate_ = 0x96A6u;
  const char* vrsKind = "none";
  if (exts && std::strstr(exts, "GL_EXT_fragment_shading_rate") != nullptr) {
    glShadingRateFn_ = reinterpret_cast<ShadingRateFn>(eglGetProcAddress("glShadingRateEXT"));
    glShadingRateCombinerOpsExt_ = reinterpret_cast<ShadingRateCombinerOpsFn>(
        eglGetProcAddress("glShadingRateCombinerOpsEXT"));
    if (glShadingRateFn_) vrsKind = "EXT";
  }
  if (!glShadingRateFn_ && exts && std::strstr(exts, "GL_QCOM_shading_rate") != nullptr) {
    glShadingRateFn_ = reinterpret_cast<ShadingRateFn>(eglGetProcAddress("glShadingRateQCOM"));
    if (glShadingRateFn_) vrsKind = "QCOM";
  }
  if (glShadingRateFn_) {
    while (glGetError() != GL_NO_ERROR) {}
    if (glShadingRateCombinerOpsExt_) {
      glShadingRateCombinerOpsExt_(0x96D2u /* KEEP */, 0x96D2u /* KEEP */);
    }
    const GLenum errComb = glGetError();
    glShadingRateFn_(0x96A9u /* 2x2 */);
    const GLenum err22 = glGetError();
    GLint read22 = 0;
    glGetIntegerv(0x96A4u /* GL_SHADING_RATE_EXT/QCOM */, &read22);
    const GLenum errGet = glGetError();
    glShadingRateFn_(0x96A6u /* 1x1 */);
    const GLenum err11 = glGetError();
    GLESLOG("VRS-CHECK kind=%s comb=%d errComb=0x%x err22=0x%x read22=0x%x errGet=0x%x err11=0x%x",
            vrsKind, glShadingRateCombinerOpsExt_ ? 1 : 0, errComb, err22, read22, errGet, err11);
    if (err22 != GL_NO_ERROR || err11 != GL_NO_ERROR) {
      glShadingRateFn_ = nullptr;
      vrsKind = "failed";
    }
  }

  // Mali GPUs expose zero vertex shader storage blocks, but do support texture
  // buffers (GL_EXT_texture_buffer). Use samplerBuffer for guest vertex fetch.
  GLint maxVertexSSBOs = 1;
  glGetIntegerv(GL_MAX_VERTEX_SHADER_STORAGE_BLOCKS, &maxVertexSSBOs);
  const bool useVertexTextureBuffers = maxVertexSSBOs <= 0;
  XenosGlsl::SetVertexTextureBuffers(useVertexTextureBuffers);

  if (glClipControlExt_) {
    glClipControlExt_(kGlLowerLeftExt, kGlZeroToOneExt);
  }
  GLint maxCombined = 0, maxVertTex = 0, maxFragTex = 0;
  glGetIntegerv(GL_MAX_COMBINED_TEXTURE_IMAGE_UNITS, &maxCombined);
  glGetIntegerv(GL_MAX_VERTEX_TEXTURE_IMAGE_UNITS, &maxVertTex);
  glGetIntegerv(GL_MAX_TEXTURE_IMAGE_UNITS, &maxFragTex);
  GLESLOG("EGL %d.%d + GLES '%s' on '%s' (noErr=%d clipControl=%d depthClamp=%d bufStorage=%d vrs=%d "
          "texUnits=%d/%d/%d maxVSSSBO=%d)",
          major, minor,
          reinterpret_cast<const char*>(glGetString(GL_VERSION)),
          reinterpret_cast<const char*>(glGetString(GL_RENDERER)),
          noErrorContext_ ? 1 : 0, glClipControlExt_ ? 1 : 0, hasDepthClamp_ ? 1 : 0,
          hasBufferStorage_ ? 1 : 0, glShadingRateFn_ ? 1 : 0, maxCombined, maxVertTex,
          maxFragTex, maxVertexSSBOs);

  glGenVertexArrays(1, &emptyVao_);
  glBindVertexArray(emptyVao_);
  glGenFramebuffers(1, &drawFbo_);
  glGenFramebuffers(1, &resolveFbo_);

  GLint uboAlign = 256;
  glGetIntegerv(GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT, &uboAlign);
  uboAlign_ = std::max<size_t>(static_cast<size_t>(uboAlign), 64u);

  const GLbitfield kPersistFlags =
      GL_MAP_WRITE_BIT | kGlMapPersistentBitExt | kGlMapCoherentBitExt;

  glGenBuffers(1, &uboRing_);
  glBindBuffer(GL_UNIFORM_BUFFER, uboRing_);
  uboRingPtr_ = nullptr;
  if (hasBufferStorage_) {
    glBufferStorageExt_(GL_UNIFORM_BUFFER, static_cast<GLsizeiptr>(uboRingSize_), nullptr,
                        kPersistFlags);
    uboRingPtr_ = static_cast<uint8_t*>(
        glMapBufferRange(GL_UNIFORM_BUFFER, 0, static_cast<GLsizeiptr>(uboRingSize_),
                         kPersistFlags));
  }
  if (!uboRingPtr_) {
    glBufferData(GL_UNIFORM_BUFFER, static_cast<GLsizeiptr>(uboRingSize_), nullptr, GL_STREAM_DRAW);
  }
  uboRingOffset_ = 0;
  uboHalf_ = 0;

  glGenBuffers(1, &uboPresent_);
  glBindBuffer(GL_UNIFORM_BUFFER, uboPresent_);
  glBufferData(GL_UNIFORM_BUFFER, sizeof(PresentParamsCpu), nullptr, GL_DYNAMIC_DRAW);
  glBindBuffer(GL_UNIFORM_BUFFER, 0);
  for (uint32_t s = 0; s < 32u; ++s) {
    for (uint32_t c = 0; c < 4u; ++c) {
      drawConst_.texScale[s][c] = 1.0f;
      drawConst_.texBias[s][c] = 0.0f;
    }
  }
  for (uint32_t s = 0; s < 16u; ++s) {
    for (uint32_t c = 0; c < 4u; ++c) {
      drawConst_.texUvScale[s][c] = 1.0f;
    }
  }

  glGenBuffers(1, &indexBuf_);
  glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexBuf_);
  indexBufPtr_ = nullptr;
  if (hasBufferStorage_) {
    glBufferStorageExt_(GL_ELEMENT_ARRAY_BUFFER, static_cast<GLsizeiptr>(indexBufCap_), nullptr,
                        kPersistFlags);
    indexBufPtr_ = static_cast<uint8_t*>(
        glMapBufferRange(GL_ELEMENT_ARRAY_BUFFER, 0, static_cast<GLsizeiptr>(indexBufCap_),
                         kPersistFlags));
  }
  if (!indexBufPtr_) {
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, static_cast<GLsizeiptr>(indexBufCap_), nullptr,
                 GL_STREAM_DRAW);
  }
  indexRingOffset_ = 0;
  indexHalf_ = 0;
  lastEbo_ = indexBuf_;
  GLESLOG("persistent ring maps: ubo=%d idx=%d", uboRingPtr_ ? 1 : 0, indexBufPtr_ ? 1 : 0);
  eglReady_ = true;
  return true;
}

bool Gles3Backend::EnsureInitialized(rex::IPhysicalMemory* memory,
                                     rex::IPhysicalWriteWatch* watch) {
  if (!InitEgl()) return false;
  if (shaders_.PresentLanczosProgram() == 0) {
    shaders_.Initialize(cacheDir_, display_, config_, context_, noErrorContext_);
    resources_.SetUseVertexTextureBuffers(XenosGlsl::VertexTextureBuffers());
    resources_.Initialize(memory, watch);
  }
  UpdatePendingSurface();
  return true;
}

void Gles3Backend::DestroySurface() {
  if (surface_ != EGL_NO_SURFACE) {
    if (display_ != EGL_NO_DISPLAY && pbuffer_ != EGL_NO_SURFACE && context_ != EGL_NO_CONTEXT) {
      eglMakeCurrent(display_, pbuffer_, pbuffer_, context_);
    }
    eglDestroySurface(display_, surface_);
    surface_ = EGL_NO_SURFACE;
  }
  if (boundWindow_) {
    ANativeWindow_release(boundWindow_);
    boundWindow_ = nullptr;
  }
}

void Gles3Backend::UpdatePendingSurface() {
  if (!eglReady_) return;
  ANativeWindow* nextWin = nullptr;
  bool dirty = false;
  {
    std::lock_guard lock(surfaceMutex_);
    if (windowDirty_) {
      dirty = true;
      windowDirty_ = false;
      nextWin = pendingWindow_;
      pendingWindow_ = nullptr;
    }
  }
  if (!dirty) return;

  DestroySurface();
  if (nextWin) {
    surface_ = eglCreateWindowSurface(display_, config_, nextWin, nullptr);
    if (surface_ == EGL_NO_SURFACE) {
      GLESERR("eglCreateWindowSurface failed (0x%x)", eglGetError());
      ANativeWindow_release(nextWin);
      return;
    }
    boundWindow_ = nextWin;
    if (!eglMakeCurrent(display_, surface_, surface_, context_)) {
      GLESERR("eglMakeCurrent(window) failed (0x%x)", eglGetError());
      DestroySurface();
      return;
    }
    eglSwapInterval(display_, currentVsync_ ? 1 : 0);
    if (glClipControlExt_) glClipControlExt_(kGlLowerLeftExt, kGlZeroToOneExt);
    glBindVertexArray(emptyVao_);
    EGLint w = 0, h = 0;
    eglQuerySurface(display_, surface_, EGL_WIDTH, &w);
    eglQuerySurface(display_, surface_, EGL_HEIGHT, &h);
    if (w > 0 && h > 0) {
      surfaceWidth_.store(static_cast<uint32_t>(w), std::memory_order_relaxed);
      surfaceHeight_.store(static_cast<uint32_t>(h), std::memory_order_relaxed);
    }
    GLESLOG("attached ANativeWindow EGLSurface %dx%d", w, h);
  }
}

void Gles3Backend::ShutdownOnGpuThread() {
  if (!eglReady_) return;
  resources_.Shutdown();
  shaders_.Shutdown();
  if (emptyVao_) { glDeleteVertexArrays(1, &emptyVao_); emptyVao_ = 0; }
  if (drawFbo_) { glDeleteFramebuffers(1, &drawFbo_); drawFbo_ = 0; }
  if (resolveFbo_) { glDeleteFramebuffers(1, &resolveFbo_); resolveFbo_ = 0; }
  auto delFence = [](GLsync& f) {
    if (f) { glDeleteSync(f); f = nullptr; }
  };
  delFence(uboHalfFence_[0]);
  delFence(uboHalfFence_[1]);
  delFence(indexHalfFence_[0]);
  delFence(indexHalfFence_[1]);
  if (uboRing_ && uboRingPtr_) {
    glBindBuffer(GL_UNIFORM_BUFFER, uboRing_);
    glUnmapBuffer(GL_UNIFORM_BUFFER);
    uboRingPtr_ = nullptr;
  }
  if (indexBuf_ && indexBufPtr_) {
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexBuf_);
    glUnmapBuffer(GL_ELEMENT_ARRAY_BUFFER);
    indexBufPtr_ = nullptr;
  }
  auto delBuf = [](GLuint& b) { if (b) { glDeleteBuffers(1, &b); b = 0; } };
  delBuf(uboRing_);
  delBuf(uboPresent_);
  delBuf(indexBuf_);
  uboRingOffset_ = 0;
  indexRingOffset_ = 0;

  DestroySurface();
  if (display_ != EGL_NO_DISPLAY) {
    eglMakeCurrent(display_, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    if (pbuffer_ != EGL_NO_SURFACE) { eglDestroySurface(display_, pbuffer_); pbuffer_ = EGL_NO_SURFACE; }
    if (context_ != EGL_NO_CONTEXT) { eglDestroyContext(display_, context_); context_ = EGL_NO_CONTEXT; }
    eglTerminate(display_);
    display_ = EGL_NO_DISPLAY;
  }
  eglReady_ = false;
  std::lock_guard lock(surfaceMutex_);
  if (pendingWindow_) { ANativeWindow_release(pendingWindow_); pendingWindow_ = nullptr; }
  windowDirty_ = false;
}

bool Gles3Backend::BeginFrame(uint64_t frame) {
  UpdatePendingSurface();
  shaders_.PollCompleted();
  gpuProfActive_ = false;
  resolveDumpActive_ = false;
  frameResolves_ = 0;
  sampleDrawBreak_ = ((frame & 31u) == 0u);
  lastResolveKey_ = ResolveKey{};
  drawsSinceResolve_ = 0;
  lastResolveDestBase_ = 0;
  lastColorResolveSrcTex_ = 0;
  sameDestResolveStreak_ = 0;
  only3DMeshDrawsSinceResolve_ = true;
  refractChainVs_ = 0;
  refractChainDstBase_ = 0;
  refractChainSrcTex_ = 0;
  refractChainDraws_ = 0;
  refractChainValid_ = false;
  pendingResolve_.valid = false;
  SetShadingRate(0x96A6u);
  std::memset(boundVbTex_, 0, sizeof(boundVbTex_));
  if (diagFile_) {
    std::fclose(static_cast<FILE*>(diagFile_));
    diagFile_ = nullptr;
  }
  if ((frame % 30u) == 0u) {
    static constexpr const char* kTrigPath = "/sdcard/Android/data/com.bioshock1.recomp/files/bs1_dump.trig";
    static constexpr const char* kOutPath = "/sdcard/Android/data/com.bioshock1.recomp/files/bs1_frame.txt";
    if (access(kTrigPath, F_OK) == 0) {
      unlink(kTrigPath);
      FILE* fp = std::fopen(kOutPath, "w");
      if (fp) {
        diagFile_ = fp;
        diagDrawIdx_ = 0;
        std::fprintf(fp, "=== BS1-FRAME-DUMP frame=%llu ===\n",
                     static_cast<unsigned long long>(frame));
      }
    }
  }
  if ((frame & 127u) == 0u) {
    // Match textures_ periodic eviction cadence so TexSlotCache::hwSwizzlePtr can never dangle.
    ++resolveGen_;
  }
  if (resources_.BeginFrame(frame)) {
    ++resolveGen_;
    for (uint32_t i = 0; i < 4; ++i) lastFboColor_[i] = 0;
    lastFboDepth_ = 0;
    drawFboBound_ = false;
    stateDirty_ = true;
    std::memset(boundTex_, 0, sizeof(boundTex_));
    std::memset(boundTexTarget_, 0, sizeof(boundTexTarget_));
    std::memset(boundSampler_, 0, sizeof(boundSampler_));
    return true;
  }
  return false;
}

void Gles3Backend::SetShadingRate(GLenum rate) {
  if (glShadingRateFn_ && lastShadingRate_ != rate) {
    glShadingRateFn_(rate);
    lastShadingRate_ = rate;
  }
}

void Gles3Backend::FlushPendingResolve() {
  if (!pendingResolve_.valid) return;
  const PendingResolve pr = pendingResolve_;
  pendingResolve_.valid = false;
  ++resolveStats_.directCopy;
  if (gpuProfActive_) {
    using clk = std::chrono::steady_clock;
    auto nowMs = []() {
      return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
    };
    glFinish();
    const double tBeforeCopy = nowMs();
    const double drawMs = tBeforeCopy - gpuProfLastStampMs_;
    glCopyImageSubData(pr.srcTex, GL_TEXTURE_2D, 0, pr.srcX0, pr.srcY0, 0,
                       pr.dstTex, GL_TEXTURE_2D, 0, 0, 0, 0,
                       static_cast<GLsizei>(pr.hostW), static_cast<GLsizei>(pr.hostH), 1);
    glFinish();
    const double tAfterCopy = nowMs();
    const double copyMs = tAfterCopy - tBeforeCopy;
    gpuProfTotalDrawMs_ += drawMs;
    gpuProfTotalCopyMs_ += copyMs;
    gpuProfLastStampMs_ = tAfterCopy;
    GLESLOG("GPU-PROF: FLUSH C %ux%u base=0x%08x | draws=%u(rect=%u idx=%u at=%u sk=%u vrs=%u) tex=%u(slow=%u srgb=%u) | drawGpu=%.2fms copyGpu=%.2fms lastPs=%016llx(len=%u)",
            pr.hostW, pr.hostH, pr.destBase, gpuProfPassDraws_, gpuProfPassRects_,
            gpuProfPassIndices_, gpuProfPassAlphaTest_, gpuProfPassShaderKill_,
            gpuProfPassVrsDraws_, gpuProfPassFetches_, gpuProfPassAdjSlow_,
            gpuProfPassSrgb_, drawMs, copyMs, static_cast<unsigned long long>(gpuProfPassLastPs_),
            gpuProfPassMaxPsLen_);
    gpuProfPassDraws_ = 0;
    gpuProfPassIndices_ = 0;
    gpuProfPassRects_ = 0;
    gpuProfPassFetches_ = 0;
    gpuProfPassAdjSlow_ = 0;
    gpuProfPassSrgb_ = 0;
    gpuProfPassAlphaTest_ = 0;
    gpuProfPassShaderKill_ = 0;
    gpuProfPassVrsDraws_ = 0;
    gpuProfPassLastPs_ = 0;
    gpuProfPassLastVs_ = 0;
    gpuProfPassMaxPsLen_ = 0;
  } else {
    glCopyImageSubData(pr.srcTex, GL_TEXTURE_2D, 0, pr.srcX0, pr.srcY0, 0,
                       pr.dstTex, GL_TEXTURE_2D, 0, 0, 0, 0,
                       static_cast<GLsizei>(pr.hostW), static_cast<GLsizei>(pr.hostH), 1);
  }
}

void Gles3Backend::UnbindTexturesMatching(GLuint tex) {
  if (!tex) return;
  for (uint32_t u = 0; u < 24; ++u) {
    if (boundTex_[u] == tex) {
      glActiveTexture(GL_TEXTURE0 + u);
      glBindTexture(boundTexTarget_[u], 0);
      glBindSampler(u, 0);
      boundTex_[u] = 0;
      boundSampler_[u] = 0;
    }
  }
}

void Gles3Backend::ApplyBlendState(const uint32_t blendControl[4], uint32_t colorMask,
                                   const float blendFactor[4], bool forceAll) {
  if (forceAll || std::memcmp(lastBlendFactor_, blendFactor, sizeof(lastBlendFactor_)) != 0) {
    glBlendColor(blendFactor[0], blendFactor[1], blendFactor[2], blendFactor[3]);
  }
  for (uint32_t i = 0; i < 4; ++i) {
    const uint32_t cm = (colorMask >> (i * 4)) & 0xFu;
    if (forceAll || ((lastColorMask_ >> (i * 4)) & 0xFu) != cm) {
      glColorMaski(i, (cm & 1u) != 0, (cm & 2u) != 0, (cm & 4u) != 0, (cm & 8u) != 0);
    }

    const uint32_t bc = blendControl[i];
    if (!forceAll && lastBlendCtrl_[i] == bc) continue;
    const uint32_t srcRgb = bc & 0x1Fu;
    const uint32_t opRgb = (bc >> 5) & 7u;
    const uint32_t dstRgb = (bc >> 8) & 0x1Fu;
    const uint32_t srcA = (bc >> 16) & 0x1Fu;
    const uint32_t opA = (bc >> 21) & 7u;
    const uint32_t dstA = (bc >> 24) & 0x1Fu;
    const bool enabled = !(srcRgb == 1u && dstRgb == 0u && opRgb == 0u &&
                           srcA == 1u && dstA == 0u && opA == 0u);
    if (enabled) {
      glEnablei(GL_BLEND, i);
      glBlendEquationSeparatei(i, GlBlendOp(opRgb), GlBlendOp(opA));
      glBlendFuncSeparatei(i, GlBlendFactor(srcRgb, false), GlBlendFactor(dstRgb, false),
                           GlBlendFactor(srcA, true), GlBlendFactor(dstA, true));
    } else {
      glDisablei(GL_BLEND, i);
    }
  }
}

void Gles3Backend::ApplyDepthStencilState(uint32_t depthControl, uint32_t stencilRefMask,
                                          uint32_t stencilRefMaskBF, bool hasDepth,
                                          bool polygonal, bool cullFront, bool cullBack,
                                          bool forceAll) {
  if (!hasDepth) {
    if (forceAll || lastHasDepth_) {
      glDisable(GL_DEPTH_TEST);
      glDepthMask(GL_FALSE);
      glDisable(GL_STENCIL_TEST);
    }
    return;
  }

  const bool prevHadDepth = !forceAll && lastHasDepth_;
  const uint32_t diff = prevHadDepth ? (lastDepthCtrl_ ^ depthControl) : 0xFFFFFFFFu;

  const bool stencilEn = (depthControl & 1u) != 0;
  const bool depthTest = (depthControl & 2u) != 0;
  const bool depthWrite = (depthControl & 4u) != 0;
  const uint32_t zFunc = (depthControl >> 4) & 7u;
  const bool backStencilEn = (depthControl & 0x80u) != 0;

  if ((diff & 0x76u) != 0u) {
    if (depthTest) {
      if (!prevHadDepth || (lastDepthCtrl_ & 2u) == 0u) {
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(GlCompare(zFunc));
        glDepthMask(depthWrite ? GL_TRUE : GL_FALSE);
      } else {
        if ((diff & 0x70u) != 0u) glDepthFunc(GlCompare(zFunc));
        if ((diff & 4u) != 0u) glDepthMask(depthWrite ? GL_TRUE : GL_FALSE);
      }
    } else if (!prevHadDepth || (lastDepthCtrl_ & 2u) != 0u) {
      glDisable(GL_DEPTH_TEST);
      glDepthMask(GL_FALSE);
    }
  }

  const bool stencilChanged =
      !prevHadDepth || ((diff & 0xFFFFFF81u) != 0u) ||
      (stencilEn && (lastStencilRef_ != stencilRefMask || lastStencilRefBF_ != stencilRefMaskBF ||
                     lastDepthPoly_ != polygonal || lastCullFront_ != cullFront ||
                     lastCullBack_ != cullBack));
  if (stencilChanged) {
    if (stencilEn) {
      if (!prevHadDepth || (lastDepthCtrl_ & 1u) == 0u) glEnable(GL_STENCIL_TEST);
      const bool useBf = polygonal && backStencilEn && cullFront && !cullBack;
      const uint32_t fRefMask = useBf ? stencilRefMaskBF : stencilRefMask;
      const uint32_t bRefMask = backStencilEn ? stencilRefMaskBF : stencilRefMask;

      const GLint fRef = static_cast<GLint>(fRefMask & 0xFFu);
      const GLuint fRead = (fRefMask >> 8) & 0xFFu;
      const GLuint fWrite = (fRefMask >> 16) & 0xFFu;
      glStencilFuncSeparate(GL_FRONT, GlCompare((depthControl >> 8) & 7u), fRef, fRead);
      glStencilOpSeparate(GL_FRONT, GlStencilOp((depthControl >> 11) & 7u),
                          GlStencilOp((depthControl >> 17) & 7u),
                          GlStencilOp((depthControl >> 14) & 7u));
      glStencilMaskSeparate(GL_FRONT, fWrite);

      if (backStencilEn) {
        const GLint bRef = static_cast<GLint>(bRefMask & 0xFFu);
        const GLuint bRead = (bRefMask >> 8) & 0xFFu;
        const GLuint bWrite = (bRefMask >> 16) & 0xFFu;
        glStencilFuncSeparate(GL_BACK, GlCompare((depthControl >> 20) & 7u), bRef, bRead);
        glStencilOpSeparate(GL_BACK, GlStencilOp((depthControl >> 23) & 7u),
                            GlStencilOp((depthControl >> 29) & 7u),
                            GlStencilOp((depthControl >> 26) & 7u));
        glStencilMaskSeparate(GL_BACK, bWrite);
      } else {
        glStencilFuncSeparate(GL_BACK, GlCompare((depthControl >> 8) & 7u), fRef, fRead);
        glStencilOpSeparate(GL_BACK, GlStencilOp((depthControl >> 11) & 7u),
                            GlStencilOp((depthControl >> 17) & 7u),
                            GlStencilOp((depthControl >> 14) & 7u));
        glStencilMaskSeparate(GL_BACK, fWrite);
      }
    } else if (!prevHadDepth || (lastDepthCtrl_ & 1u) != 0u) {
      glDisable(GL_STENCIL_TEST);
    }
  }
}

void Gles3Backend::ApplyRasterizerState(uint32_t suScModeControl, uint32_t clipControl,
                                        bool rectangles, float slopeBias, float depthBiasUnits,
                                        bool forceAll) {
  // Xenos PA_SU_SC_MODE_CNTL bit 2: 0 = CCW front in screen space (Y-down), 1 = CW front in
  // screen space (Y-down). In GL_LOWER_LEFT with Y-down coordinates mapped directly to GL window Y
  // (no vertical flip), screen-space CW corresponds to GL_CCW and screen-space CCW to GL_CW.
  if (forceAll || (((lastSuSc_ ^ suScModeControl) >> 2) & 1u) != 0u) {
    const bool guestCw = ((suScModeControl >> 2) & 1u) != 0;
    glFrontFace(guestCw ? GL_CCW : GL_CW);
  }

  if (forceAll || lastRects_ != rectangles || ((lastSuSc_ ^ suScModeControl) & 3u) != 0u) {
    if (rectangles) {
      glDisable(GL_CULL_FACE);
    } else {
      const bool cullFront = (suScModeControl & 1u) != 0;
      const bool cullBack = (suScModeControl & 2u) != 0;
      if (cullFront && !cullBack) {
        glEnable(GL_CULL_FACE);
        glCullFace(GL_FRONT);
      } else if (cullBack && !cullFront) {
        glEnable(GL_CULL_FACE);
        glCullFace(GL_BACK);
      } else {
        glDisable(GL_CULL_FACE);
      }
    }
  }

  if (hasDepthClamp_ && (forceAll || (((lastClipCtrl_ ^ clipControl) >> 16) & 1u) != 0u)) {
    const bool clipDisable = ((clipControl >> 16) & 1u) != 0;
    if (clipDisable) glEnable(kGlDepthClampExt);
    else glDisable(kGlDepthClampExt);
  }

  if (forceAll || lastSlopeBias_ != slopeBias || lastDepthBias_ != depthBiasUnits) {
    if (slopeBias != 0.0f || depthBiasUnits != 0.0f) {
      glEnable(GL_POLYGON_OFFSET_FILL);
      glPolygonOffset(slopeBias, depthBiasUnits);
    } else if (forceAll || lastSlopeBias_ != 0.0f || lastDepthBias_ != 0.0f) {
      glDisable(GL_POLYGON_OFFSET_FILL);
    }
  }
}

bool Gles3Backend::ExecuteDraw(const uint32_t* regs, uint32_t initiator, uint32_t indexBase,
                               rex::IPhysicalMemory* memory, uint32_t vsConstGen,
                               uint32_t psConstGen, uint32_t boolConstGen) {
  const bool sampleBreak = sampleDrawBreak_ && !gpuProfActive_;
  auto sampleNowMs = []() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
  };
  const double dbT0 = sampleBreak ? sampleNowMs() : 0.0;
  const uint32_t primitive = initiator & 0x3Fu;
  const uint32_t sourceSelect = (initiator >> 6) & 3u;
  const bool wideIndices = ((initiator >> 11) & 1u) != 0;
  const uint32_t indexCount = initiator >> 16;
  const uint32_t modeControl = regs[kRegModeControl];
  const uint32_t surfaceInfo = regs[kRegSurfaceInfo];
  const uint32_t pitch = surfaceInfo & 0x3FFFu;
  if (indexCount == 0 || modeControl == 0 || pitch == 0) return false;

  GLenum glTopo = GL_TRIANGLES;
  bool rectangles = false;
  bool convertQuads = false;
  bool convertFan = false;
  bool convertLineLoop = false;
  switch (primitive) {
    case 1: glTopo = GL_POINTS; break;
    case 2: glTopo = GL_LINES; break;
    case 3: glTopo = GL_LINE_STRIP; break;
    case 4: glTopo = GL_TRIANGLES; break;
    case 5: glTopo = GL_TRIANGLE_FAN; break;
    case 6: glTopo = GL_TRIANGLE_STRIP; break;
    case 8: glTopo = GL_TRIANGLES; rectangles = true; break;
    case 12: glTopo = GL_LINE_STRIP; convertLineLoop = true; break;
    case 13: glTopo = GL_TRIANGLES; convertQuads = true; break;
    default: return false;
  }

  const uint32_t suScModeControl = regs[kRegSuScModeControl];
  const bool polygonal = !rectangles && primitive != 1 && primitive != 2 && primitive != 3 &&
                         primitive != 12;
  const bool cullFront = (suScModeControl & 1u) != 0;
  const bool cullBack = (suScModeControl & 2u) != 0;
  if (polygonal && cullFront && cullBack) return false;

  const Gles3Shaders::Handle vsH = shaders_.Current(false);
  Gles3Shaders::Handle psH = shaders_.Current(true);
  const Gles3Shaders::Stage* vs = shaders_.GetStage(vsH);
  const Gles3Shaders::Stage* ps = shaders_.GetStage(psH);
  if (!vs || vs->failed || !ps || ps->failed) return false;

  // Any draw invalidates a cached EDRAM->host resolve: the source surface changed.
  ++drawsSinceResolve_;

  const uint32_t colorMask = regs[kRegColorMask];
  const uint32_t colorControl = regs[kRegColorControl];
  const bool depthOnly = ((modeControl & 7u) == 5u) || ((colorMask & 0xFFFFu) == 0u);
  const bool alphaTestEnabled = (((colorControl >> 3) & 1u) != 0) && ((colorControl & 7u) != 7u);
  if (depthOnly && !ps->writesDepth && !ps->usesKill && !alphaTestEnabled) {
    psH = 0;
  }
  const bool pixelGenEnabled = (psH != 0) && (((regs[kRegProgramControl] >> 18) & 1u) != 0);
  const uint32_t bc0 = regs[kRegBlendControl0];
  bool forceHighp = false;
  if constexpr (XenosGlsl::UseMediump()) {
    const bool isAlphaBlended = (bc0 == 0x07060706u || bc0 == 0x01060106u || bc0 == 0x07010701u);
    const bool isDepthWriteOff = ((regs[kRegDepthControl] & 4u) == 0u);
    forceHighp = (psH != 0 && !ps->writesDepth && isAlphaBlended && isDepthWriteOff);
    if (psH != 0 && !ps->writesDepth && !forceHighp) {
      for (const XenosGlsl::TextureFetch& fetch : ps->textureFetches) {
        if (fetch.dimension != 3u) {
          const uint32_t tAddr = regs[kRegFetchConstants + fetch.slot * 6u + 1u] & 0xFFFFF000u;
          if (resources_.IsResolvedDepth(tAddr)) {
            forceHighp = true;
            break;
          }
        }
      }
    }
  }

  GLuint prog = 0;
  if (lastLinkedProg_ != 0 && lastVsH_ == vsH && lastPsH_ == psH &&
      lastRectProg_ == rectangles && lastAlphaProg_ == alphaTestEnabled &&
      lastPixelGenProg_ == pixelGenEnabled && lastHighpProg_ == forceHighp) {
    prog = lastLinkedProg_;
  } else {
    prog = shaders_.GetLinkedProgram(vsH, psH, rectangles, alphaTestEnabled, pixelGenEnabled,
                                     forceHighp);
    lastVsH_ = vsH;
    lastPsH_ = psH;
    lastRectProg_ = rectangles;
    lastAlphaProg_ = alphaTestEnabled;
    lastPixelGenProg_ = pixelGenEnabled;
    lastHighpProg_ = forceHighp;
    lastLinkedProg_ = prog;
  }
  if (!prog) return false;

  // Target sizing & scissor
  const uint32_t tl = regs[kRegScissorTopLeft];
  const uint32_t br = regs[kRegScissorBottomRight];
  const uint32_t winOff = regs[kRegWindowOffset];
  const bool ignoreWinOff = (tl & 0x80000000u) != 0;
  const int32_t offX = ignoreWinOff ? 0 : (static_cast<int32_t>(winOff << 17) >> 17);
  const int32_t offY = ignoreWinOff ? 0 : (static_cast<int32_t>(winOff << 1) >> 17);
  const int32_t bottom = static_cast<int32_t>((br >> 16) & 0x7FFFu) + offY;
  if (bottom > 0 && resources_.EnsureRows(surfaceInfo, static_cast<uint32_t>(bottom))) {
    for (uint32_t i = 0; i < 4; ++i) lastFboColor_[i] = 0;
    lastFboDepth_ = 0;
    drawFboBound_ = false;
  }

  const uint32_t colorInfos[4] = {
      regs[kRegColorInfo0], regs[kRegColorInfo1], regs[kRegColorInfo2], regs[kRegColorInfo3]};
  const uint32_t depthInfo = regs[kRegDepthInfo];
  const uint32_t depthControl = regs[kRegDepthControl];
  const bool isRectClear = (primitive == 8u && indexCount <= 6u);
  const uint32_t msaa = (surfaceInfo >> 16) & 3u;

  GLuint colorTex[4] = {};
  const Gles3Resources::ColorTarget* boundColors[4] = {};
  uint32_t colorCount = 0;
  const Gles3Resources::ColorTarget* primaryColor = nullptr;
  if (!depthOnly) {
    const uint32_t rtMask = ps->colourTargets & 0xFu;
    for (uint32_t i = 0; i < 4 && (rtMask >> i) != 0u; ++i) {
      if (((rtMask >> i) & 1u) == 0) continue;
      if (((colorMask >> (i * 4)) & 0xFu) == 0) continue;
      const Gles3Resources::ColorTarget* ct =
          isRectClear ? resources_.PrimaryColorTargetAt(colorInfos[i], pitch, msaa) : nullptr;
      if (!ct) ct = resources_.ColorTargetFor(colorInfos[i], surfaceInfo);
      if (!ct || !ct->tex) continue;
      bool dup = false;
      for (uint32_t j = 0; j < i; ++j) {
        if (colorTex[j] == ct->tex) { dup = true; break; }
      }
      if (dup) continue;
      colorTex[i] = ct->tex;
      boundColors[i] = ct;
      colorCount = i + 1;
      if (!primaryColor) primaryColor = ct;
    }
  }

  GLuint depthTex = 0;
  const Gles3Resources::DepthTarget* boundDepth = nullptr;
  if ((depthControl & 3u) != 0) {
    const Gles3Resources::DepthTarget* dt =
        isRectClear ? resources_.PrimaryDepthTargetAt(depthInfo, pitch, msaa) : nullptr;
    if (!dt) dt = resources_.DepthTargetFor(depthInfo, surfaceInfo);
    if (dt && dt->tex) {
      if (!primaryColor || (dt->width == primaryColor->width && dt->height == primaryColor->height)) {
        depthTex = dt->tex;
        boundDepth = dt;
      }
    }
  } else if (drawFboBound_ && lastFboDepth_ != 0 && primaryColor &&
             colorTex[0] == lastFboColor_[0] &&
             colorTex[1] == lastFboColor_[1] &&
             colorTex[2] == lastFboColor_[2] &&
             colorTex[3] == lastFboColor_[3]) {
    // Keep the existing matching-size depth attachment mounted on drawFbo_ across
    // depth-disabled draws (GL_DEPTH_TEST and GL_STENCIL_TEST are disabled below),
    // avoiding two glFramebufferTexture2D + glDrawBuffers GMEM render-pass splits on Adreno!
    depthTex = lastFboDepth_;
  }
  // Keep existing matching-size color attachment(s) mounted across depth/stencil-only draws
  // (e.g. BioShock's 35+ stencil light-volume draws interleaved inside the main lighting pass!).
  // effectiveColorMask below forces glColorMaski(0..3, FALSE, FALSE, FALSE, FALSE) when depthOnly,
  // so zero color bits are written while avoiding ~70 full-screen GMEM tile flushes per frame!
  if (depthOnly && colorCount == 0 && drawFboBound_ && depthTex != 0 &&
      lastFboDepth_ == depthTex && lastFboColor_[0] != 0) {
    for (uint32_t i = 0; i < 4; ++i) {
      colorTex[i] = lastFboColor_[i];
      if (colorTex[i]) colorCount = i + 1;
    }
  }
  if (colorCount == 0 && depthTex == 0) return false;
  if (!depthOnly) {
    for (uint32_t i = 0; i < 4; ++i) {
      if (boundColors[i]) ++boundColors[i]->drawGen;
    }
  }
  if (boundDepth && ((depthControl & 4u) != 0 || (depthControl & 1u) != 0)) {
    ++boundDepth->drawGen;
  }

  // Emulate Xenos unified EDRAM clear aliasing between color formats and D24S8 depth-unit fast
  // clears: BioShock 1 (XDK 5426) clears its 1280x720 RGBA8 shadow-mask buffer at edramBase=0x0
  // using either the start-of-frame RGBA16F clear at ed=0x0 or a depth-only D24S8 fullscreen rect
  // (RB_MODECONTROL=kDepth, Z_ALWAYS+Z_WRITE, stencilRef=0) targeting edramBase=0x0. Without
  // clearing the aliased GL_RGBA8 ColorTarget, frame N-1's tonemapped scene + HUD persists into
  // frame N's additive shadow mask, causing 1-0-1-0 every-other-frame light strobing & RGB artifacts.
  if (isRectClear) {
    const uint32_t expectedPitch = (msaa == 2u) ? (pitch * 2u) : pitch;
    GLuint clearedTex[4] = {};
    uint32_t clearedCount = 0u;
    if (depthOnly) {
      const bool fullDepthOverwrite = ((depthControl & 0x76u) == 0x76u);
      const uint32_t stRef = regs[kRegStencilRefMask] & 0xFFu;
      if (fullDepthOverwrite && stRef == 0u) {
        clearedCount = resources_.ClearAliasedColorTargetsAt(
            depthInfo & 0xFFFu, expectedPitch, 0u, /*onlyRgba8=*/true, clearedTex, 4u);
      }
    } else if (primaryColor && (colorMask & 0xFu) == 0xFu) {
      clearedCount = resources_.ClearAliasedColorTargetsAt(
          primaryColor->edramBase, primaryColor->pitch, primaryColor->tex,
          /*onlyRgba8=*/false, clearedTex, 4u);
    }
    for (uint32_t ci = 0; ci < clearedCount; ++ci) {
      UnbindTexturesMatching(clearedTex[ci]);
    }
    static std::atomic<uint32_t> s_aliasClearLogs{0};
    if (clearedCount > 0u && s_aliasClearLogs.fetch_add(1, std::memory_order_relaxed) < 8u) {
      GLESLOG("BS1-ALIAS-CLEAR: dOnly=%d mode=%u ci0=0x%x di=0x%x surf=0x%x(p=%u m=%u->%u) "
              "dc=0x%08x st=0x%08x cm=0x%x cleared=%u",
              depthOnly ? 1 : 0, modeControl & 7u, colorInfos[0], depthInfo, surfaceInfo,
              pitch, msaa, expectedPitch, depthControl, regs[kRegStencilRefMask], colorMask,
              clearedCount);
    }
  }

  // Manage coplanar sibling water-tile deferred refraction resolves:
  // Sibling opaque 3D water tiles using the same VS and sampling the same refraction target
  // never refract through each other, so keep pendingResolve_ deferred across them. The moment
  // a different shader samples destBase (e.g. waterfall/glass over water), or a 2D/post-process
  // draw or target switch arrives, flush pendingResolve_ immediately before drawing!
  if (!depthOnly && colorCount > 0 && (refractChainValid_ || pendingResolve_.valid)) {
    const bool is3DColorDraw = ((depthControl & 2u) != 0) && !isRectClear && colorCount == 1u;
    const bool isOpaqueColor = (bc0 == 0x00010001u);
    bool samplesChainDst = false;
    if (psH != 0) {
      const uint32_t targetBase =
          pendingResolve_.valid ? pendingResolve_.destBase : refractChainDstBase_;
      const uint32_t targetAddr = targetBase & 0x1FFFF000u;
      for (const XenosGlsl::TextureFetch& f : ps->textureFetches) {
        if (f.dimension != 3u) {
          const uint32_t tAddr = regs[kRegFetchConstants + f.slot * 6u + 1u] & 0x1FFFF000u;
          if (tAddr == targetAddr) {
            samplesChainDst = true;
            break;
          }
        }
      }
    }
    if (refractChainValid_ && is3DColorDraw && colorTex[0] == refractChainSrcTex_ &&
        isOpaqueColor && samplesChainDst && (refractChainVs_ == 0u || refractChainVs_ == vsH)) {
      refractChainVs_ = vsH;
      ++refractChainDraws_;
    } else {
      refractChainValid_ = false;
      refractChainDraws_ = 0u;
      if (pendingResolve_.valid &&
          (!is3DColorDraw || colorTex[0] != pendingResolve_.srcTex || samplesChainDst)) {
        FlushPendingResolve();
      }
    }
    if (!is3DColorDraw) {
      only3DMeshDrawsSinceResolve_ = false;
    }
  } else if (!depthOnly && colorCount > 0) {
    const bool is3DColorDraw = ((depthControl & 2u) != 0) && !isRectClear && colorCount == 1u;
    if (!is3DColorDraw) {
      only3DMeshDrawsSinceResolve_ = false;
    }
  }

  uint32_t targetW = 0, targetH = 0;
  float scaleX = 1.0f, scaleY = 1.0f;
  uint32_t boundPitch = 0, boundRows = 0, boundMsaa = 0;
  if (primaryColor && primaryColor->pitch > 0 && primaryColor->rows > 0) {
    targetW = primaryColor->width;
    targetH = primaryColor->height;
    boundPitch = primaryColor->pitch;
    boundRows = primaryColor->rows;
    boundMsaa = primaryColor->msaa;
  } else if (boundDepth && boundDepth->pitch > 0 && boundDepth->rows > 0) {
    targetW = boundDepth->width;
    targetH = boundDepth->height;
    boundPitch = boundDepth->pitch;
    boundRows = boundDepth->rows;
    boundMsaa = boundDepth->msaa;
  } else {
    resources_.TargetSize(surfaceInfo, 4, targetW, targetH, scaleX, scaleY);
  }
  if (boundPitch > 0 && boundRows > 0 && pitch > 0) {
    if (boundPitch != pitch) {
      const uint32_t tSx = (boundMsaa == 2u) ? 2u : 1u;
      const uint32_t tSy = (boundMsaa >= 1u) ? 2u : 1u;
      const uint32_t cMsaa = (surfaceInfo >> 16) & 3u;
      const uint32_t cSx = (cMsaa == 2u) ? 2u : 1u;
      const uint32_t cSy = (cMsaa >= 1u) ? 2u : 1u;
      const uint64_t num = static_cast<uint64_t>(boundRows) * boundPitch * tSx * tSy;
      const uint64_t den = static_cast<uint64_t>(pitch) * cSx * cSy;
      const uint32_t clearH = std::max<uint32_t>(
          1u, static_cast<uint32_t>((num + den / 2u) / std::max<uint64_t>(1u, den)));
      scaleX = static_cast<float>(targetW) / static_cast<float>(pitch);
      scaleY = static_cast<float>(targetH) / static_cast<float>(clearH);
    } else {
      scaleX = static_cast<float>(targetW) / static_cast<float>(boundPitch);
      scaleY = static_cast<float>(targetH) / static_cast<float>(boundRows);
    }
  }
  if (targetW == 0 || targetH == 0) return false;

  int32_t sx0, sy0, sx1, sy1;
  if (scaleX == 1.0f && scaleY == 1.0f) {
    sx0 = std::max<int32_t>(0, static_cast<int32_t>(tl & 0x7FFFu) + offX);
    sy0 = std::max<int32_t>(0, static_cast<int32_t>((tl >> 16) & 0x7FFFu) + offY);
    sx1 = std::min<int32_t>(static_cast<int32_t>(targetW), static_cast<int32_t>(br & 0x7FFFu) + offX);
    sy1 = std::min<int32_t>(static_cast<int32_t>(targetH), static_cast<int32_t>((br >> 16) & 0x7FFFu) + offY);
  } else {
    sx0 = std::max(0, static_cast<int32_t>(std::lround((static_cast<int32_t>(tl & 0x7FFFu) + offX) * scaleX)));
    sy0 = std::max(0, static_cast<int32_t>(std::lround((static_cast<int32_t>((tl >> 16) & 0x7FFFu) + offY) * scaleY)));
    sx1 = std::min(static_cast<int32_t>(targetW),
                   static_cast<int32_t>(std::lround((static_cast<int32_t>(br & 0x7FFFu) + offX) * scaleX)));
    sy1 = std::min(static_cast<int32_t>(targetH),
                   static_cast<int32_t>(std::lround((static_cast<int32_t>((br >> 16) & 0x7FFFu) + offY) * scaleY)));
  }
  if (sx1 <= sx0 || sy1 <= sy0) return false;

  // Bind draw FBO & prevent SRV/RTV read-write hazards.
  // CRITICAL FOR ADRENO TILED GPUs: only call glFramebufferTexture2D / glDrawBuffers when the
  // attachment set actually changes; calling them per-draw forces GMEM tile flushes on every draw!
  bool fboChanged = !drawFboBound_ || lastFboDepth_ != depthTex;
  for (uint32_t i = 0; i < 4 && !fboChanged; ++i) {
    if (lastFboColor_[i] != colorTex[i]) fboChanged = true;
  }
  if (!drawFboBound_) {
    glBindFramebuffer(GL_FRAMEBUFFER, drawFbo_);
    drawFboBound_ = true;
  }
  if (fboChanged) {
    if (gpuProfActive_) ++gpuProfFboSwitches_;
    GLenum drawBufs[4] = {GL_NONE, GL_NONE, GL_NONE, GL_NONE};
    for (uint32_t i = 0; i < 4; ++i) {
      UnbindTexturesMatching(colorTex[i]);
      if (lastFboColor_[i] != colorTex[i]) {
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0 + i, GL_TEXTURE_2D, colorTex[i],
                               0);
        lastFboColor_[i] = colorTex[i];
      }
      if (colorTex[i]) drawBufs[i] = GL_COLOR_ATTACHMENT0 + i;
    }
    UnbindTexturesMatching(depthTex);
    if (lastFboDepth_ != depthTex) {
      glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_TEXTURE_2D, depthTex,
                             0);
      lastFboDepth_ = depthTex;
    }
    glDrawBuffers(4, drawBufs);
  }

  if (stateDirty_ || lastVpW_ != targetW || lastVpH_ != targetH) {
    glViewport(0, 0, static_cast<GLsizei>(targetW), static_cast<GLsizei>(targetH));
    lastVpW_ = targetW;
    lastVpH_ = targetH;
  }
  if (stateDirty_ || !lastScissorEnabled_) {
    glEnable(GL_SCISSOR_TEST);
    lastScissorEnabled_ = true;
  }
  const int32_t sw = sx1 - sx0;
  const int32_t sh = sy1 - sy0;
  if (stateDirty_ || lastScissor_[0] != sx0 || lastScissor_[1] != sy0 ||
      lastScissor_[2] != sw || lastScissor_[3] != sh) {
    glScissor(sx0, sy0, sw, sh);
    lastScissor_[0] = sx0;
    lastScissor_[1] = sy0;
    lastScissor_[2] = sw;
    lastScissor_[3] = sh;
  }

  // Rasterizer, blend, depth/stencil state (shadow-cached to skip redundant GL driver calls)
  float polyScale = 0.0f, polyOffset = 0.0f;
  if (((suScModeControl >> 11) & 7u) != 0u) {
    if (polygonal) {
      if (((suScModeControl >> 11) & 1u) && !cullFront) {
        polyScale = RegFloat(regs, kRegPolyOffsetFrontScale + 0);
        polyOffset = RegFloat(regs, kRegPolyOffsetFrontScale + 1);
      }
      if (((suScModeControl >> 12) & 1u) && !cullBack && polyScale == 0.0f && polyOffset == 0.0f) {
        polyScale = RegFloat(regs, kRegPolyOffsetFrontScale + 2);
        polyOffset = RegFloat(regs, kRegPolyOffsetFrontScale + 3);
      }
    } else if ((suScModeControl >> 13) & 1u) {
      polyScale = RegFloat(regs, kRegPolyOffsetFrontScale + 0);
      polyOffset = RegFloat(regs, kRegPolyOffsetFrontScale + 1);
    }
  }
  const float hostSlope = polyScale * (1.0f / 16.0f) * std::max(scaleX, scaleY);
  const float hostUnits = polyOffset * 16777215.0f;
  const uint32_t clipCtrl = regs[kRegClipControl];
  if (stateDirty_ || lastSuSc_ != suScModeControl || lastClipCtrl_ != clipCtrl ||
      lastRects_ != rectangles || lastSlopeBias_ != hostSlope || lastDepthBias_ != hostUnits) {
    ApplyRasterizerState(suScModeControl, clipCtrl, rectangles, hostSlope, hostUnits, stateDirty_);
    lastSuSc_ = suScModeControl;
    lastClipCtrl_ = clipCtrl;
    lastRects_ = rectangles;
    lastSlopeBias_ = hostSlope;
    lastDepthBias_ = hostUnits;
  }

  const uint32_t blendControls[4] = {
      regs[kRegBlendControl0], regs[kRegBlendControl1], regs[kRegBlendControl2], regs[kRegBlendControl3]};
  const uint32_t effectiveColorMask = depthOnly ? 0u : colorMask;
  if (stateDirty_ || effectiveColorMask != 0u || lastColorMask_ != 0u) {
    float blendFactor[4] = {
        RegFloat(regs, kRegBlendRed + 0), RegFloat(regs, kRegBlendRed + 1),
        RegFloat(regs, kRegBlendRed + 2), RegFloat(regs, kRegBlendRed + 3)};
    if (stateDirty_ || lastColorMask_ != effectiveColorMask ||
        std::memcmp(lastBlendCtrl_, blendControls, sizeof(blendControls)) != 0 ||
        std::memcmp(lastBlendFactor_, blendFactor, sizeof(blendFactor)) != 0) {
      ApplyBlendState(blendControls, effectiveColorMask, blendFactor, stateDirty_);
      lastColorMask_ = effectiveColorMask;
      std::memcpy(lastBlendCtrl_, blendControls, sizeof(blendControls));
      std::memcpy(lastBlendFactor_, blendFactor, sizeof(blendFactor));
    }
  }

  const uint32_t stencilRef = regs[kRegStencilRefMask];
  const uint32_t stencilRefBF = regs[kRegStencilRefMaskBF];
  const bool hasDepth = (depthTex != 0);
  if (stateDirty_ || lastDepthCtrl_ != depthControl || lastStencilRef_ != stencilRef ||
      lastStencilRefBF_ != stencilRefBF || lastHasDepth_ != hasDepth ||
      lastDepthPoly_ != polygonal || lastCullFront_ != cullFront || lastCullBack_ != cullBack) {
    ApplyDepthStencilState(depthControl, stencilRef, stencilRefBF, hasDepth, polygonal, cullFront,
                           cullBack, stateDirty_ || lastDepthCtrl_ == ~0u);
    lastDepthCtrl_ = depthControl;
    lastStencilRef_ = stencilRef;
    lastStencilRefBF_ = stencilRefBF;
    lastHasDepth_ = hasDepth;
    lastDepthPoly_ = polygonal;
    lastCullFront_ = cullFront;
    lastCullBack_ = cullBack;
  }
  stateDirty_ = false;

  // Hardware Variable Rate Shading (Adreno 6xx/7xx):
  // Keep 1x1 full resolution at <=360p (already 50+ FPS) and on Z-prepass, shadows, bloom,
  // tonemap, HUD/UI, and cutscenes. At 540p+, apply 2x2 VRS across ALL 3D HDR scene lighting
  // & water passes (including usesKill/alphaTest draws whose 1x1 silhouettes were already
  // established by the Z-prepass!).
  if (glShadingRateFn_) {
    GLenum wantRate = 0x96A6u;  // 1x1
    if (!depthOnly && psH != 0 && colorCount >= 1u && primaryColor != nullptr &&
        primaryColor->internalFormat == GL_RGBA16F && targetW >= 800u && targetH >= 420u &&
        ((depthControl & 2u) != 0) && !rectangles && !ps->writesDepth) {
      wantRate = 0x96A9u;  // 2x2
    } else if (depthOnly && psH == 0 && !rectangles && targetW >= 800u && targetH >= 420u &&
               lastShadingRate_ == 0x96A9u) {
      // Depth/stencil rasterization always runs at full 1x1 resolution regardless of VRS rate;
      // keeping 2x2 across interleaved depth/stencil-only draws avoids ~70 Adreno VRS toggles/frame.
      wantRate = 0x96A9u;
    }
    SetShadingRate(wantRate);
  }

  // DrawConstants UBO
  uint32_t vteFlags = regs[kRegVteControl];
  float vpOffX = (vteFlags & 0x2u) ? RegFloat(regs, kRegViewportXScale + 1) : 0.0f;
  float vpOffY = (vteFlags & 0x8u) ? RegFloat(regs, kRegViewportXScale + 3) : 0.0f;
  if ((suScModeControl & (1u << 16)) != 0) {
    const float wx = static_cast<float>(static_cast<int32_t>(winOff << 17) >> 17);
    const float wy = static_cast<float>(static_cast<int32_t>(winOff << 1) >> 17);
    if (wx != 0.0f || wy != 0.0f) {
      vpOffX += wx;
      vpOffY += wy;
      vteFlags |= 0x2u | 0x8u;
    }
  }

  drawConst_.viewportScale[0] = RegFloat(regs, kRegViewportXScale + 0);
  drawConst_.viewportOffset[0] = vpOffX;
  drawConst_.viewportScale[1] = RegFloat(regs, kRegViewportXScale + 2);
  drawConst_.viewportOffset[1] = vpOffY;
  drawConst_.viewportScale[2] = RegFloat(regs, kRegViewportXScale + 4);
  drawConst_.viewportOffset[2] = RegFloat(regs, kRegViewportXScale + 5);
  drawConst_.viewportScale[3] = 0.0f;
  drawConst_.viewportOffset[3] = 0.0f;
  drawConst_.targetSize[0] = static_cast<float>(pitch);
  drawConst_.targetSize[1] = scaleY > 0.0f ? static_cast<float>(targetH) / scaleY : 720.0f;
  drawConst_.targetSize[2] = 1.0f / static_cast<float>(pitch);
  drawConst_.targetSize[3] = targetH > 0 ? scaleY / static_cast<float>(targetH) : 1.0f / 720.0f;
  drawConst_.flags[0] = vteFlags | (((regs[kRegVertexControl] & 1u) != 0) ? 0x10000u : 0u);
  if (psH != 0u) {
    drawConst_.flags[1] = alphaTestEnabled ? (colorControl & 7u) : 7u;
    drawConst_.flags[2] = alphaTestEnabled ? regs[kRegAlphaReference] : 0u;
    // Bitmask of active RTs using Xenos 7e3 unsigned float (k_2_10_10_10_FLOAT = 3 / 12):
    // emulated on signed GL_RGBA16F, so fragment shaders clamp RGB to [0, 31.875] and A to [0, 1]
    // to prevent negative/Inf HDR writes and negative (1 - src.a) blend factors on underwater/fog passes.
    uint32_t rt7e3Mask = 0u;
    for (uint32_t i = 0; i < 4; ++i) {
      const uint32_t cfmt = (colorInfos[i] >> 16) & 0xFu;
      if (cfmt == 3u || cfmt == 12u) {
        rt7e3Mask |= (1u << i);
      }
    }
    drawConst_.flags[3] = rt7e3Mask;
    drawConst_.pixelGen[0] = scaleX > 0.0f ? 1.0f / scaleX : 1.0f;
    drawConst_.pixelGen[1] = scaleY > 0.0f ? 1.0f / scaleY : 1.0f;
    drawConst_.pixelGen[2] =
        pixelGenEnabled ? static_cast<float>((regs[kRegContextMisc] >> 8) & 0xFFu) : 0.0f;
    drawConst_.pixelGen[3] = pixelGenEnabled ? 1.0f : 0.0f;
    for (uint32_t i = 0; i < 4; ++i) {
      int32_t eb = static_cast<int32_t>((colorInfos[i] >> 20) & 0x3Fu);
      if (eb >= 32) eb -= 64;
      drawConst_.colorExpBias[i] = (eb == 0) ? 1.0f : std::ldexp(1.0f, eb);
    }
  }

  const double dbT1 = sampleBreak ? sampleNowMs() : 0.0;
  if (sampleBreak) drawBreak_.setupMs += (dbT1 - dbT0) * 32.0;

  // Bind textures & configure hardware GL_TEXTURE_SWIZZLE_RGBA + texSize/texScale/texBias/texFlags
  const uint32_t curWriteSeq = resources_.CurrentWriteSeq();
  bool drawConstModified = false;
  auto swizEnum = [](uint32_t sel) -> GLint {
    switch (sel & 7u) {
      case 0: return GL_RED;
      case 1: return GL_GREEN;
      case 2: return GL_BLUE;
      case 3: return GL_ALPHA;
      case 4: return GL_ZERO;
      default: return GL_ONE;
    }
  };
  auto applyHwSwizzle = [&](uint32_t binding, GLenum target, uint32_t* hwSwizPtr, uint32_t swiz) {
    if (hwSwizPtr && *hwSwizPtr != swiz) {
      glActiveTexture(GL_TEXTURE0 + binding);
      glTexParameteri(target, GL_TEXTURE_SWIZZLE_R, swizEnum(swiz & 7u));
      glTexParameteri(target, GL_TEXTURE_SWIZZLE_G, swizEnum((swiz >> 3u) & 7u));
      glTexParameteri(target, GL_TEXTURE_SWIZZLE_B, swizEnum((swiz >> 6u) & 7u));
      glTexParameteri(target, GL_TEXTURE_SWIZZLE_A, swizEnum((swiz >> 9u) & 7u));
      *hwSwizPtr = swiz;
    }
  };
  auto bindStageTextures = [&](const Gles3Shaders::Stage* st) {
    if (!st) return;
    for (const XenosGlsl::TextureFetch& fetch : st->textureFetches) {
      if (fetch.binding >= 24) continue;
      const uint32_t base = kRegFetchConstants + fetch.slot * 6u;
      const uint32_t* words = &regs[base];
      const GLenum target = (fetch.dimension == 3u) ? GL_TEXTURE_CUBE_MAP : GL_TEXTURE_2D;

      // Fast path: if this slot's 6 fetch words and resolve generation are unchanged and the
      // texture's guest memory range has not been dirtied since last check, reuse cached state!
      if (fetch.slot < 32u) {
        TexSlotCache& sc = texSlotCache_[fetch.slot];
        if (sc.valid && sc.resolveGen == resolveGen_ &&
            std::memcmp(sc.words, words, 24u) == 0 &&
            (sc.writeSeq == curWriteSeq ||
             (sc.watchArmed &&
              resources_.IsRangeCleanWithSeq(sc.physAddr, sc.byteSize, sc.writeSeq, curWriteSeq)))) {
          GLuint tex = sc.tex;
          for (uint32_t c = 0; c < colorCount; ++c) {
            if (tex && tex == colorTex[c]) {
              tex = sc.isCube ? resources_.WhiteTextureCube() : resources_.WhiteTexture2D();
            }
          }
          if (tex && tex == depthTex) tex = resources_.WhiteTexture2D();
          if (target == GL_TEXTURE_CUBE_MAP && !sc.isCube) tex = resources_.WhiteTextureCube();
          if (target == GL_TEXTURE_2D && sc.isCube) tex = resources_.WhiteTexture2D();
          if (tex == sc.tex) {
            if (boundTex_[fetch.binding] != tex || boundTexTarget_[fetch.binding] != target) {
              glActiveTexture(GL_TEXTURE0 + fetch.binding);
              glBindTexture(target, tex);
              boundTex_[fetch.binding] = tex;
              boundTexTarget_[fetch.binding] = target;
            }
            if (sc.hwSwizzlePtr) {
              applyHwSwizzle(fetch.binding, target, sc.hwSwizzlePtr, sc.swizzle);
            }
            if (boundSampler_[fetch.binding] != sc.smp) {
              glBindSampler(fetch.binding, sc.smp);
              boundSampler_[fetch.binding] = sc.smp;
            }
            continue;
          }
        }
      }

      uint32_t tw = 1, th = 1;
      bool isCube = false;
      bool hwSrgb = false;
      uint32_t* hwSwizPtr = nullptr;
      const Gles3Resources::Resolved* rSurf = nullptr;
      Gles3Resources::TexWatchMeta watchMeta{};
      const GLuint rawTex =
          resources_.TextureFor(words, tw, th, isCube, rSurf, &hwSrgb, &hwSwizPtr, curWriteSeq,
                                &watchMeta);
      GLuint tex = rawTex;
      // Never sample an attached FBO texture!
      for (uint32_t c = 0; c < 4; ++c) {
        if (tex && tex == colorTex[c]) tex = isCube ? resources_.WhiteTextureCube() : resources_.WhiteTexture2D();
      }
      if (tex && tex == depthTex) tex = resources_.WhiteTexture2D();

      const GLuint texBeforeGuard = tex;
      if (target == GL_TEXTURE_CUBE_MAP && !isCube) tex = resources_.WhiteTextureCube();
      if (target == GL_TEXTURE_2D && isCube) tex = resources_.WhiteTexture2D();
      if (tex != rawTex) {
        hwSwizPtr = nullptr;
        hwSrgb = false;
      }

      // Skybox investigation: log cube-texture fetches and whether the GLES path
      // substituted the 1x1 white fallback (which would make the sky disappear).
      if (fetch.dimension == 3u || isCube) {
        static std::atomic<uint32_t> s_cubeFetchLogs{0};
        if (s_cubeFetchLogs.fetch_add(1, std::memory_order_relaxed) < 16u) {
          GLESLOG("SKY-DIAG cube fetch: vs=%u ps=%u slot=%u fetchDim=%u constDim=%u "
                  "base=0x%X fmt=%u %ux%u texBefore=0x%X texFinal=0x%X whiteCube=0x%X fallback=%s",
                  vsH, psH, fetch.slot, fetch.dimension, (words[5] >> 9) & 3u,
                  words[1] & 0xFFFFF000u, words[1] & 0x3Fu, tw, th,
                  texBeforeGuard, tex, resources_.WhiteTextureCube(),
                  (tex != texBeforeGuard) ? "YES" : "no");
        }
      }

      const GLuint smp = (rSurf && rSurf->isDepth)
                             ? resources_.NearestClampSampler()
                             : resources_.SamplerFor(words);
      if (boundTex_[fetch.binding] != tex || boundTexTarget_[fetch.binding] != target) {
        glActiveTexture(GL_TEXTURE0 + fetch.binding);
        glBindTexture(target, tex);
        boundTex_[fetch.binding] = tex;
        boundTexTarget_[fetch.binding] = target;
      }
      if (boundSampler_[fetch.binding] != smp) {
        glBindSampler(fetch.binding, smp);
        boundSampler_[fetch.binding] = smp;
      }

      if (fetch.slot < 32) {
        const float ts0 = static_cast<float>(tw);
        const float ts1 = static_cast<float>(th);
        const float ts2 = tw > 0 ? 1.0f / ts0 : 1.0f;
        const float ts3 = th > 0 ? 1.0f / ts1 : 1.0f;
        if (drawConst_.texSize[fetch.slot][0] != ts0 ||
            drawConst_.texSize[fetch.slot][1] != ts1) {
          drawConst_.texSize[fetch.slot][0] = ts0;
          drawConst_.texSize[fetch.slot][1] = ts1;
          drawConst_.texSize[fetch.slot][2] = ts2;
          drawConst_.texSize[fetch.slot][3] = ts3;
          drawConstTexSizeDirty_ = true;
        }
        // Scale normalized UVs when a resolved texture was padded to Xenos EDRAM tile height
        // (e.g. BioShock's 320x180 bloom/DOF buffer resolved as 320x184 across 18 ping-pong passes).
        const uint32_t fetchW = (words[2] & 0x1FFFu) + 1u;
        const uint32_t fetchH = ((words[2] >> 13) & 0x1FFFu) + 1u;
        const float uvSx = (rSurf && tw > 0u && fetchW > 0u && fetchW < tw)
                               ? (static_cast<float>(fetchW) / static_cast<float>(tw))
                               : 1.0f;
        const float uvSy = (rSurf && th > 0u && fetchH > 0u && fetchH < th)
                               ? (static_cast<float>(fetchH) / static_cast<float>(th))
                               : 1.0f;
        float* uvDst = &drawConst_.texUvScale[fetch.slot >> 1u][(fetch.slot & 1u) ? 2u : 0u];
        if (uvDst[0] != uvSx || uvDst[1] != uvSy) {
          uvDst[0] = uvSx;
          uvDst[1] = uvSy;
          drawConstModified = true;
        }

        uint32_t swizzle = (words[3] >> 1) & 0xFFFu;
        const uint32_t origSwizzle = swizzle;
        if (rSurf && rSurf->rbSwapped) {
          uint32_t unswapped = 0;
          for (uint32_t i = 0; i < 4; ++i) {
            uint32_t sel = (swizzle >> (i * 3)) & 7u;
            if (sel == 0u) sel = 2u;
            else if (sel == 2u) sel = 0u;
            unswapped |= (sel << (i * 3));
          }
          swizzle = unswapped;
        }
        const uint32_t texFmt = words[1] & 0x3Fu;
        const bool repRRRR = (rSurf && rSurf->isDepth) || texFmt == 2u || texFmt == 8u ||
                              texFmt == 9u || texFmt == 22u || texFmt == 23u || texFmt == 24u ||
                              texFmt == 27u || texFmt == 30u || texFmt == 36u || texFmt == 46u ||
                              texFmt == 47u || texFmt == 58u || texFmt == 59u;
        const bool repRGGG = (texFmt == 10u || texFmt == 25u || texFmt == 28u || texFmt == 31u ||
                              texFmt == 37u || texFmt == 49u);
        if (repRRRR || repRGGG) {
          uint32_t rep = 0;
          for (uint32_t i = 0; i < 4; ++i) {
            uint32_t sel = (swizzle >> (i * 3)) & 7u;
            if (repRRRR && sel < 4u) sel = 0u;
            else if (repRGGG && (sel == 2u || sel == 3u)) sel = 1u;
            rep |= (sel << (i * 3));
          }
          swizzle = rep;
        }
        if (hwSwizPtr) {
          applyHwSwizzle(fetch.binding, target, hwSwizPtr, swizzle);
        }

        const uint32_t rawSigns = (words[0] >> 2) & 0xFFu;
        uint32_t permutedSigns = 0;
        for (uint32_t i = 0; i < 4; ++i) {
          const uint32_t origSel = (origSwizzle >> (i * 3)) & 7u;
          const uint32_t compSign = origSel < 4u ? ((rawSigns >> (origSel * 2)) & 3u) : 0u;
          permutedSigns |= (compSign << (i * 2));
        }
        int32_t expAdj = static_cast<int32_t>((words[3] >> 13) & 0x3Fu);
        if (expAdj >= 32) expAdj -= 64;
        // A resolve that used glCopyImageSubData stored its exponent bias and clamp
        // on the resolved texture instead of applying them in a fullscreen pass.
        // Fold them into texScale/texBias/texFlags so sampling executes in one FMA.
        uint8_t deferredClamp = 0u;
        if (rSurf) {
          expAdj += rSurf->expBias;
          deferredClamp = rSurf->clampMode;
        }
        const float expScale = (expAdj == 0) ? 1.0f : std::ldexp(1.0f, expAdj);
        float newScale[4];
        float newBias[4];
        uint32_t newFlags = deferredClamp & 3u;
        for (uint32_t i = 0; i < 4; ++i) {
          const uint32_t mode = (permutedSigns >> (i * 2u)) & 3u;
          const uint32_t sel = (swizzle >> (i * 3u)) & 7u;
          if (mode == 3u && !hwSrgb) {
            newFlags |= (4u << i);
          }
          if (mode == 2u) {
            if (!hwSwizPtr && sel == 4u) {
              newScale[i] = 0.0f;
              newBias[i] = -expScale;
            } else {
              newScale[i] = 2.0f * expScale;
              newBias[i] = -expScale;
            }
          } else {
            if (!hwSwizPtr && sel == 4u) {
              newScale[i] = 0.0f;
              newBias[i] = 0.0f;
            } else {
              newScale[i] = expScale;
              newBias[i] = 0.0f;
            }
          }
        }
        uint32_t& slotFlags = drawConst_.texFlags[fetch.slot >> 2u][fetch.slot & 3u];
        if (std::memcmp(drawConst_.texScale[fetch.slot], newScale, 16u) != 0 ||
            std::memcmp(drawConst_.texBias[fetch.slot], newBias, 16u) != 0 ||
            slotFlags != newFlags) {
          std::memcpy(drawConst_.texScale[fetch.slot], newScale, 16u);
          std::memcpy(drawConst_.texBias[fetch.slot], newBias, 16u);
          slotFlags = newFlags;
          drawConstModified = true;
        }

        TexSlotCache& sc = texSlotCache_[fetch.slot];
        std::memcpy(sc.words, words, 24u);
        sc.tex = rawTex;
        sc.smp = smp;
        sc.isCube = isCube;
        sc.watchArmed = watchMeta.watchArmed;
        sc.physAddr = watchMeta.physAddr;
        sc.byteSize = watchMeta.byteSize;
        sc.swizzle = swizzle;
        sc.hwSwizzlePtr = hwSwizPtr;
        sc.writeSeq = curWriteSeq;
        sc.resolveGen = resolveGen_;
        sc.valid = true;
      }
    }
  };
  bindStageTextures(vs);
  if (psH) bindStageTextures(ps);

  if (gpuProfActive_) {
    ++gpuProfPassDraws_;
    gpuProfPassIndices_ += indexCount;
    if (rectangles) ++gpuProfPassRects_;
    if (alphaTestEnabled) ++gpuProfPassAlphaTest_;
    if (psH && ps->usesKill) ++gpuProfPassShaderKill_;
    if (lastShadingRate_ != 0x96A6u) ++gpuProfPassVrsDraws_;
    if (psH) {
      gpuProfPassLastPs_ = ps->hash;
      gpuProfPassLastVs_ = vs->hash;
      const uint32_t glslLen = static_cast<uint32_t>(ps->glslSource.size());
      if (glslLen > gpuProfPassMaxPsLen_) gpuProfPassMaxPsLen_ = glslLen;
      for (const XenosGlsl::TextureFetch& fetch : ps->textureFetches) {
        ++gpuProfPassFetches_;
        if (fetch.slot < 32u) {
          const uint32_t fl = drawConst_.texFlags[fetch.slot >> 2u][fetch.slot & 3u];
          if (fl != 0u) {
            ++gpuProfPassAdjSlow_;
            if ((fl & 0x3Cu) != 0u) ++gpuProfPassSrgb_;
          }
          if (gpuProfPassDraws_ <= 2u) {
            const uint32_t fBase = kRegFetchConstants + fetch.slot * 6u;
            const uint32_t tAddr = regs[fBase + 1] & 0xFFFFF000u;
            if (const auto* rs = resources_.ResolvedAt(tAddr)) {
              const uint32_t fW = (regs[fBase + 2] & 0x1FFFu) + 1u;
              const uint32_t fH = ((regs[fBase + 2] >> 13) & 0x1FFFu) + 1u;
              GLESLOG("GPU-PROF-TEX: pass=#%02u d=%u slot=%u base=0x%08x fetch=%ux%u rGuest=%ux%u "
                      "rHost=%ux%u tgt=%ux%u(g=%ux%u) vp=(%.1f,%.1f,%.1f,%.1f) vte=0x%x sc=(%d,%d,%d,%d) rect=%d",
                      frameResolves_ + 1u, gpuProfPassDraws_, fetch.slot, tAddr, fW, fH,
                      rs->guestWidth, rs->guestHeight, rs->width, rs->height,
                      targetW, targetH, boundPitch, boundRows,
                      drawConst_.viewportScale[0], drawConst_.viewportOffset[0],
                      drawConst_.viewportScale[1], drawConst_.viewportOffset[1],
                      vteFlags, sx0, sy0, sx1, sy1, rectangles ? 1 : 0);
            }
          }
        }
      }
    }
  }

  // Bathysphere projector cutscene investigation: log the exact GL state of the two
  // passes implicated by the 946-draw dump (see docs/10-STATUS.md). Must run AFTER
  // bindStageTextures so texFlags[] reflects this draw, not the previous one.
  {
    static bool loggedFog = false;
    static bool loggedSpot = false;
    // Key on the distinctive blend state rather than the microcode hash: the
    // translator version (and therefore the hash) changes with GLSL edits.
    const bool isFog = blendControls[0] == 0x07060706u;
    const bool isSpot = blendControls[0] == 0x04000400u;
    if ((isFog && !loggedFog) || (isSpot && !loggedSpot)) {
      if (isFog) loggedFog = true;
      if (isSpot) loggedSpot = true;
      GLESLOG(
          "CUTSCENE-DIAG ps=%016llx vs=%016llx bc0=0x%08x dc=0x%08x stencil=0x%08x "
          "stencilBF=0x%08x colorMask=0x%08x colorControl=0x%08x colorInfo=0x%08x "
          "colorClear=0x%08x alphaRef=0x%08x depthTex=%u colorCount=%u "
          "hasStencil=%u depthTest=%u depthWrite=%u fetches=%zu",
          static_cast<unsigned long long>(ps->hash), static_cast<unsigned long long>(vs->hash),
          blendControls[0], depthControl, stencilRef, stencilRefBF, colorMask, colorControl,
          colorInfos[0], regs[kRegCopyColorClear], regs[kRegAlphaReference],
          depthTex != 0 ? 1u : 0u, colorCount, (depthControl & 1u) != 0 ? 1u : 0u,
          (depthControl & 2u) != 0 ? 1u : 0u, (depthControl & 4u) != 0 ? 1u : 0u,
          ps->textureFetches.size());
      for (const XenosGlsl::TextureFetch& fetch : ps->textureFetches) {
        if (fetch.binding >= 24 || fetch.slot >= 32) continue;
        const uint32_t base = kRegFetchConstants + fetch.slot * 6u;
        const uint32_t w1 = regs[base + 1];
        const uint32_t w2 = regs[base + 2];
        const uint32_t w3 = regs[base + 3];
        const auto* rs = resources_.ResolvedAt(w1 & 0xFFFFF000u);
        GLESLOG("CUTSCENE-DIAG   fetch slot=%u dim=%u base=0x%08x fmt=%u size=%ux%u swizzle=0x%03x "
                "fl=0x%02x resolved=%u isDepth=%u",
                fetch.slot, fetch.dimension, w1 & 0xFFFFF000u, w1 & 0x3Fu,
                (w2 & 0x1FFFu) + 1u, ((w2 >> 13) & 0x1FFFu) + 1u, (w3 >> 1) & 0xFFFu,
                drawConst_.texFlags[fetch.slot >> 2u][fetch.slot & 3u], rs ? 1u : 0u,
                rs && rs->isDepth ? 1u : 0u);
      }
    }
  }

  if (diagFile_) {
    FILE* fp = static_cast<FILE*>(diagFile_);
    ++diagDrawIdx_;
    std::fprintf(
        fp,
        "DRAW #%u prim=%u idx=%u rect=%d ci0=0x%x(fmt=0x%x) bc0=0x%08x dc=0x%08x st=%08x cm=0x%x "
        "vte=0x%x dOnly=%d vs=%016llx ps=%016llx\n",
        diagDrawIdx_, primitive, indexCount, rectangles ? 1 : 0, colorInfos[0],
        primaryColor ? static_cast<unsigned>(primaryColor->internalFormat) : 0u,
        blendControls[0], depthControl, stencilRef, colorMask, vteFlags, depthOnly ? 1 : 0,
        static_cast<unsigned long long>(vs->hash),
        static_cast<unsigned long long>(psH ? ps->hash : 0ull));
    if (psH) {
      for (const XenosGlsl::TextureFetch& fetch : ps->textureFetches) {
        if (fetch.slot >= 32u) continue;
        const uint32_t fb = kRegFetchConstants + fetch.slot * 6u;
        const uint32_t w0 = regs[fb + 0];
        const uint32_t w1 = regs[fb + 1];
        const uint32_t w2 = regs[fb + 2];
        const uint32_t w3 = regs[fb + 3];
        const uint32_t w5 = regs[fb + 5];
        const auto* rs = resources_.ResolvedAt(w1 & 0xFFFFF000u);
        std::fprintf(
            fp,
            "  TEX s=%u dim=%u/%u base=0x%08x fmt=%u %ux%u sw=0x%03x sgn=0x%02x res=%d isD=%d "
            "sc=(%.3f,%.3f,%.3f,%.3f) bi=(%.2f,%.2f,%.2f,%.2f) fl=0x%x\n",
            fetch.slot, fetch.dimension, (w5 >> 9) & 3u, w1 & 0xFFFFF000u, w1 & 0x3Fu,
            (w2 & 0x1FFFu) + 1u, ((w2 >> 13) & 0x1FFFu) + 1u, (w3 >> 1) & 0xFFFu,
            (w0 >> 2) & 0xFFu, rs ? 1 : 0, (rs && rs->isDepth) ? 1 : 0,
            drawConst_.texScale[fetch.slot][0], drawConst_.texScale[fetch.slot][1],
            drawConst_.texScale[fetch.slot][2], drawConst_.texScale[fetch.slot][3],
            drawConst_.texBias[fetch.slot][0], drawConst_.texBias[fetch.slot][1],
            drawConst_.texBias[fetch.slot][2], drawConst_.texBias[fetch.slot][3],
            drawConst_.texFlags[fetch.slot >> 2u][fetch.slot & 3u]);
      }
      bool hasResColor = false, hasResDepth = false;
      for (const XenosGlsl::TextureFetch& fetch : ps->textureFetches) {
        if (fetch.slot >= 32u) continue;
        const uint32_t w1 = regs[kRegFetchConstants + fetch.slot * 6u + 1u];
        const auto* rs = resources_.ResolvedAt(w1 & 0xFFFFF000u);
        if (rs) {
          if (rs->isDepth) hasResDepth = true;
          else hasResColor = true;
        }
      }
      const bool isWaterPuddle = (hasResColor && hasResDepth);
      if (blendControls[0] != 0x00010001u || rectangles || isWaterPuddle) {
        const size_t maxC = isWaterPuddle ? 32u : 8u;
        const size_t n = ps->constantMap.empty() ? maxC : std::min<size_t>(ps->constantMap.size(), maxC);
        for (size_t ci = 0; ci < n; ++ci) {
          const uint32_t regIdx = ps->constantMap.empty() ? static_cast<uint32_t>(ci) : ps->constantMap[ci];
          const float* fv = reinterpret_cast<const float*>(&regs[kRegPixelConstants + regIdx * 4u]);
          std::fprintf(fp, "  PC[%u]=(%.4g,%.4g,%.4g,%.4g)", regIdx, fv[0], fv[1], fv[2], fv[3]);
        }
        if (n > 0) std::fprintf(fp, "\n");
      }
      if (isWaterPuddle) {
        static uint64_t s_dumpedPs[16] = {};
        static uint32_t s_dumpedCount = 0;
        bool seen = false;
        for (uint32_t di = 0; di < s_dumpedCount; ++di) {
          if (s_dumpedPs[di] == ps->hash) { seen = true; break; }
        }
        if (!seen && s_dumpedCount < 16u) {
          s_dumpedPs[s_dumpedCount++] = ps->hash;
          FILE* sfp = std::fopen("/sdcard/Android/data/com.bioshock1.recomp/files/bs1_water_ps.txt",
                                 s_dumpedCount == 1u ? "w" : "a");
          if (sfp) {
            if (s_dumpedCount == 1u) {
              std::fprintf(sfp, "=== VS %016llx ===\n%s\n",
                           static_cast<unsigned long long>(vs->hash), vs->glslSource.c_str());
            }
            std::fprintf(sfp, "=== PS %016llx ===\n%s\n",
                         static_cast<unsigned long long>(ps->hash), ps->glslSource.c_str());
            std::fclose(sfp);
          }
        }
      }
    }
  }

  const double dbT2 = sampleBreak ? sampleNowMs() : 0.0;
  if (sampleBreak) drawBreak_.texMs += (dbT2 - dbT1) * 32.0;

  // Bind vertex SSBOs (Adreno) or cached GL_TEXTURE_BUFFERs (Mali)
  for (const XenosGlsl::VertexFetch& vf : vs->vertexFetches) {
    const uint32_t base = kRegFetchConstants + vf.slot * 2u;
    const uint32_t w0 = regs[base + 0];
    const uint32_t w1 = regs[base + 1];
    const uint32_t bytes = ((w1 >> 2) & 0xFFFFFFu) * 4u;
    size_t vbOff = 0, vbRange = 0;
    GLuint vbTbo = 0;
    GLuint ssbo = resources_.VertexBufferFor(w0 & ~3u, bytes, vbOff, vbRange, &vbTbo, curWriteSeq);
    if (!ssbo) return false;
    if (XenosGlsl::VertexTextureBuffers()) {
      if (vf.binding >= 16u || !vbTbo || vbRange < 4u) return false;
      const uint32_t sliceBase = static_cast<uint32_t>(vbOff >> 2);
      const uint32_t sliceLen = static_cast<uint32_t>((vbRange >> 2) - 1u);
      if (drawConst_.vbSlice[vf.binding][0] != sliceBase ||
          drawConst_.vbSlice[vf.binding][1] != sliceLen) {
        drawConst_.vbSlice[vf.binding][0] = sliceBase;
        drawConst_.vbSlice[vf.binding][1] = sliceLen;
        drawConst_.vbSlice[vf.binding][2] = 0u;
        drawConst_.vbSlice[vf.binding][3] = 0u;
        drawConstModified = true;
      }
      if (boundVbTex_[vf.binding] != vbTbo) {
        glActiveTexture(GL_TEXTURE0 + vf.binding + 16u);
        glBindTexture(GL_TEXTURE_BUFFER, vbTbo);
        boundVbTex_[vf.binding] = vbTbo;
      }
      continue;
    }
    if (vbRange > 0) {
      if (vf.binding >= 16u || boundSsbo_[vf.binding] != ssbo ||
          boundSsboOff_[vf.binding] != vbOff || boundSsboSize_[vf.binding] != vbRange) {
        glBindBufferRange(GL_SHADER_STORAGE_BUFFER, vf.binding, ssbo,
                          static_cast<GLintptr>(vbOff), static_cast<GLsizeiptr>(vbRange));
        if (vf.binding < 16u) {
          boundSsbo_[vf.binding] = ssbo;
          boundSsboOff_[vf.binding] = vbOff;
          boundSsboSize_[vf.binding] = vbRange;
        }
      }
    } else if (vf.binding >= 16u || boundSsbo_[vf.binding] != ssbo ||
               boundSsboSize_[vf.binding] != 0) {
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, vf.binding, ssbo);
      if (vf.binding < 16u) {
        boundSsbo_[vf.binding] = ssbo;
        boundSsboOff_[vf.binding] = 0;
        boundSsboSize_[vf.binding] = 0;
      }
    }
  }

  const double dbT3 = sampleBreak ? sampleNowMs() : 0.0;
  if (sampleBreak) drawBreak_.vbMs += (dbT3 - dbT2) * 32.0;

  // Upload UBOs (VS floats, PS floats, Bools+Loops, DrawConstants) via a single unsynchronized
  // ring-buffer map per draw (eliminates per-draw Adreno UBO ghosting/renaming stalls).
  auto alignUp = [this](size_t v) -> size_t {
    return (v + uboAlign_ - 1u) & ~(uboAlign_ - 1u);
  };

  size_t vsBytes = lastVsFloatBytes_;
  const void* vsSrc = lastVsFloats_;
  bool vsDirty = false;
  if (!vsFloatsValid_ || vsH != lastVsConstH_ || vsConstGen == 0u || vsConstGen != lastVsConstGen_) {
    if (vs->constantMap.empty()) {
      vsBytes = 256u * 16u;
      vsSrc = &regs[kRegVertexConstants];
    } else {
      const size_t n = std::min<size_t>(vs->constantMap.size(), 256u);
      for (size_t i = 0; i < n; ++i) {
        std::memcpy(&packedVsFloats_[i * 4], &regs[kRegVertexConstants + vs->constantMap[i] * 4u], 16);
      }
      vsBytes = n * 16u;
      vsSrc = packedVsFloats_;
    }
    vsDirty = !vsFloatsValid_ || lastVsFloatBytes_ != vsBytes ||
              (vsBytes > 0 && std::memcmp(lastVsFloats_, vsSrc, vsBytes) != 0);
    lastVsConstH_ = vsH;
    lastVsConstGen_ = vsConstGen;
  }

  size_t psBytes = lastPsFloatBytes_;
  const void* psSrc = lastPsFloats_;
  bool psDirty = false;
  if (psH) {
    if (!psFloatsValid_ || psH != lastPsConstH_ || psConstGen == 0u || psConstGen != lastPsConstGen_) {
      if (ps->constantMap.empty()) {
        psBytes = 256u * 16u;
        psSrc = &regs[kRegPixelConstants];
      } else {
        const size_t n = std::min<size_t>(ps->constantMap.size(), 256u);
        for (size_t i = 0; i < n; ++i) {
          std::memcpy(&packedPsFloats_[i * 4], &regs[kRegPixelConstants + ps->constantMap[i] * 4u], 16);
        }
        psBytes = n * 16u;
        psSrc = packedPsFloats_;
      }
      psDirty = !psFloatsValid_ || lastPsFloatBytes_ != psBytes ||
                (psBytes > 0 && std::memcmp(lastPsFloats_, psSrc, psBytes) != 0);
      lastPsConstH_ = psH;
      lastPsConstGen_ = psConstGen;
    }
  } else {
    psBytes = 0;
    psSrc = nullptr;
  }

  constexpr size_t kBoolsBytes = 40u * 4u;
  bool boolsDirty = false;
  if (!boolsValid_ || boolConstGen == 0u || boolConstGen != lastBoolConstGen_) {
    boolsDirty =
        !boolsValid_ || std::memcmp(lastBools_, &regs[kRegBoolConstants], kBoolsBytes) != 0;
    lastBoolConstGen_ = boolConstGen;
  }

  constexpr size_t kDrawBytes = sizeof(DrawConstantsCpu);
  const bool drawUsesTexSize = vs->usesTexSize || (psH != 0 && ps->usesTexSize);
  // texSize[32] only matters to shaders that actually read it (unnormalised/offset/getWeights);
  // texScale/texBias/texFlags/texUvScale/vbSlice already set drawConstModified when changed.
  bool drawDirty =
      !drawConstValid_ || drawConstModified || (drawConstTexSizeDirty_ && drawUsesTexSize) ||
      std::memcmp(&lastDrawConst_.viewportScale, &drawConst_.viewportScale, 64u) != 0 ||
      std::memcmp(&lastDrawConst_.pixelGen, &drawConst_.pixelGen, 32u) != 0;

  uboRingOffset_ = alignUp(uboRingOffset_);
  const size_t worstBytes = alignUp(std::max<size_t>(vsBytes, 16u)) +
                            alignUp(std::max<size_t>(psBytes, 16u)) +
                            alignUp(kBoolsBytes) + alignUp(kDrawBytes);
  if (uboRingPtr_) {
    const size_t halfSize = uboRingSize_ / 2u;
    const size_t halfEnd = uboHalf_ ? uboRingSize_ : halfSize;
    if (uboRingOffset_ + worstBytes > halfEnd) {
      if (uboHalfFence_[uboHalf_]) glDeleteSync(uboHalfFence_[uboHalf_]);
      uboHalfFence_[uboHalf_] = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
      uboHalf_ ^= 1;
      if (uboHalfFence_[uboHalf_]) {
        glClientWaitSync(uboHalfFence_[uboHalf_], GL_SYNC_FLUSH_COMMANDS_BIT, 500000000ULL);
        glDeleteSync(uboHalfFence_[uboHalf_]);
        uboHalfFence_[uboHalf_] = nullptr;
      }
      uboRingOffset_ = uboHalf_ ? halfSize : 0u;
      // Re-upload all UBO bindings into the fresh half so unchanged bindings (e.g. BoolConstants)
      // never remain pointed at offsets inside the half now being overwritten.
      vsDirty = true;
      psDirty = (psH != 0);
      boolsDirty = true;
      drawDirty = true;
    }
  } else if (uboRingOffset_ + worstBytes > uboRingSize_) {
    glBindBuffer(GL_UNIFORM_BUFFER, uboRing_);
    glBufferData(GL_UNIFORM_BUFFER, static_cast<GLsizeiptr>(uboRingSize_), nullptr,
                 GL_STREAM_DRAW);
    uboRingOffset_ = 0;
    vsDirty = true;
    psDirty = (psH != 0);
    boolsDirty = true;
    drawDirty = true;
  }

  const size_t vsSlot = vsDirty ? alignUp(std::max<size_t>(vsBytes, 16u)) : 0u;
  const size_t psSlot = psDirty ? alignUp(std::max<size_t>(psBytes, 16u)) : 0u;
  const size_t boolSlot = boolsDirty ? alignUp(kBoolsBytes) : 0u;
  const size_t drawSlot = drawDirty ? alignUp(kDrawBytes) : 0u;
  const size_t totalUboBytes = vsSlot + psSlot + boolSlot + drawSlot;

  if (totalUboBytes > 0) {
    const size_t baseOff = uboRingOffset_;
    uint8_t* mapped = nullptr;
    if (uboRingPtr_) {
      mapped = uboRingPtr_ + baseOff;
    } else {
      glBindBuffer(GL_UNIFORM_BUFFER, uboRing_);
      mapped = static_cast<uint8_t*>(
          glMapBufferRange(GL_UNIFORM_BUFFER, static_cast<GLintptr>(baseOff),
                           static_cast<GLsizeiptr>(totalUboBytes),
                           GL_MAP_WRITE_BIT | GL_MAP_UNSYNCHRONIZED_BIT));
    }
    size_t cur = 0;
    size_t vsOff = 0, psOff = 0, boolOff = 0, drawOff = 0;
    if (mapped) {
      if (vsDirty) {
        vsOff = baseOff + cur;
        if (vsBytes > 0) {
          std::memcpy(mapped + cur, vsSrc, vsBytes);
          if (vsSrc != lastVsFloats_) std::memcpy(lastVsFloats_, vsSrc, vsBytes);
        }
        lastVsFloatBytes_ = vsBytes;
        vsFloatsValid_ = true;
        cur += vsSlot;
      }
      if (psDirty) {
        psOff = baseOff + cur;
        if (psBytes > 0) {
          std::memcpy(mapped + cur, psSrc, psBytes);
          if (psSrc != lastPsFloats_) std::memcpy(lastPsFloats_, psSrc, psBytes);
        }
        lastPsFloatBytes_ = psBytes;
        psFloatsValid_ = true;
        cur += psSlot;
      }
      if (boolsDirty) {
        boolOff = baseOff + cur;
        std::memcpy(mapped + cur, &regs[kRegBoolConstants], kBoolsBytes);
        std::memcpy(lastBools_, &regs[kRegBoolConstants], kBoolsBytes);
        boolsValid_ = true;
        cur += boolSlot;
      }
      if (drawDirty) {
        drawOff = baseOff + cur;
        std::memcpy(mapped + cur, &drawConst_, kDrawBytes);
        std::memcpy(&lastDrawConst_.viewportScale, &drawConst_.viewportScale, 64u);
        std::memcpy(&lastDrawConst_.pixelGen, &drawConst_.pixelGen, 32u);
        drawConstValid_ = true;
        drawConstTexSizeDirty_ = false;
        cur += drawSlot;
      }
      if (!uboRingPtr_) {
        glUnmapBuffer(GL_UNIFORM_BUFFER);
      }
      uboRingOffset_ = baseOff + totalUboBytes;
      if (vsDirty) {
        glBindBufferRange(GL_UNIFORM_BUFFER, 0, uboRing_, static_cast<GLintptr>(vsOff),
                          static_cast<GLsizeiptr>(std::max<size_t>(vsBytes, 16u)));
      }
      if (psDirty) {
        glBindBufferRange(GL_UNIFORM_BUFFER, 1, uboRing_, static_cast<GLintptr>(psOff),
                          static_cast<GLsizeiptr>(std::max<size_t>(psBytes, 16u)));
      }
      if (boolsDirty) {
        glBindBufferRange(GL_UNIFORM_BUFFER, 2, uboRing_, static_cast<GLintptr>(boolOff),
                          static_cast<GLsizeiptr>(kBoolsBytes));
      }
      if (drawDirty) {
        glBindBufferRange(GL_UNIFORM_BUFFER, 3, uboRing_, static_cast<GLintptr>(drawOff),
                          static_cast<GLsizeiptr>(kDrawBytes));
      }
    }
  }

  const double dbT4 = sampleBreak ? sampleNowMs() : 0.0;
  if (sampleBreak) drawBreak_.uboMs += (dbT4 - dbT3) * 32.0;

  if (lastProg_ != prog) {
    glUseProgram(prog);
    lastProg_ = prog;
  }
  const double dbTProg = sampleBreak ? sampleNowMs() : 0.0;
  if (sampleBreak) drawBreak_.progMs += (dbTProg - dbT4) * 32.0;

  const int32_t baseVertex = static_cast<int32_t>(regs[kRegIndexOffset]);
  const bool dmaIndexed = (sourceSelect == 0u && indexBase != 0u);
  if (!dmaIndexed && !convertQuads && !convertFan && !convertLineLoop) {
    if (lastPrimRestart_) {
      glDisable(GL_PRIMITIVE_RESTART_FIXED_INDEX);
      lastPrimRestart_ = false;
    }
    glDrawArrays(glTopo, baseVertex, static_cast<GLsizei>(indexCount));
    if (sampleBreak) {
      const double tEnd = sampleNowMs();
      drawBreak_.glDrawMs += (tEnd - dbTProg) * 32.0;
      drawBreak_.callMs += (tEnd - dbT4) * 32.0;
      drawBreak_.arrayDraws += 32u;
    }
    return true;
  }

  const bool strips = (glTopo == GL_TRIANGLE_STRIP || glTopo == GL_LINE_STRIP);
  const bool resetEnabled = strips && ((suScModeControl & (1u << 21)) != 0);
  if (resetEnabled != lastPrimRestart_) {
    if (resetEnabled) glEnable(GL_PRIMITIVE_RESTART_FIXED_INDEX);
    else glDisable(GL_PRIMITIVE_RESTART_FIXED_INDEX);
    lastPrimRestart_ = resetEnabled;
  }

  // Fast path: cached static index buffer for direct indexed draws (eliminates CPU byte-swap
  // and glBufferSubData on ~95% of 3D mesh draws; uses native 16-bit GL_UNSIGNED_SHORT when !wide).
  if (dmaIndexed && !convertQuads && !convertFan && !convertLineLoop) {
    const uint32_t resetVal = regs[kRegResetIndex];
    if (GLuint staticEbo = resources_.StaticIndexBufferFor(indexBase, indexCount, wideIndices,
                                                           resetEnabled, resetVal, curWriteSeq)) {
      if (lastEbo_ != staticEbo) {
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, staticEbo);
        lastEbo_ = staticEbo;
      }
      const double dbTEbo = sampleBreak ? sampleNowMs() : 0.0;
      if (sampleBreak) drawBreak_.eboMs += (dbTEbo - dbTProg) * 32.0;
      const GLenum idxType = wideIndices ? GL_UNSIGNED_INT : GL_UNSIGNED_SHORT;
      if (baseVertex != 0) {
        glDrawElementsBaseVertex(glTopo, static_cast<GLsizei>(indexCount), idxType, nullptr,
                                 baseVertex);
      } else {
        glDrawElements(glTopo, static_cast<GLsizei>(indexCount), idxType, nullptr);
      }
      if (sampleBreak) {
        const double tEnd = sampleNowMs();
        drawBreak_.glDrawMs += (tEnd - dbTEbo) * 32.0;
        drawBreak_.callMs += (tEnd - dbT4) * 32.0;
        drawBreak_.staticDraws += 32u;
      }
      return true;
    }
  }

  // Fast zero-copy 16-bit dynamic index streaming directly into persistent 32MB indexBufPtr_:
  // eliminates scratchIdx_ allocation, halves write-combined GPU memory writes, and avoids
  // glClientWaitSync stalls when rotating the camera over dynamically sorted meshes!
  if (dmaIndexed && !wideIndices && !convertQuads && !convertFan && !convertLineLoop &&
      indexBufPtr_) {
    const size_t idxBytes16 = static_cast<size_t>(indexCount) * 2u;
    if (idxBytes16 <= indexBufCap_ / 2u) {
      const uint8_t* ptr = resources_.PhysicalPtr(indexBase & kPhysicalMask, idxBytes16);
      if (!ptr) return false;
      if (lastEbo_ != indexBuf_) {
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexBuf_);
        lastEbo_ = indexBuf_;
      }
      const size_t halfSize = indexBufCap_ / 2u;
      const size_t halfEnd = indexHalf_ ? indexBufCap_ : halfSize;
      if (indexRingOffset_ + idxBytes16 > halfEnd) {
        if (indexHalfFence_[indexHalf_]) glDeleteSync(indexHalfFence_[indexHalf_]);
        indexHalfFence_[indexHalf_] = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        indexHalf_ ^= 1;
        if (indexHalfFence_[indexHalf_]) {
          glClientWaitSync(indexHalfFence_[indexHalf_], GL_SYNC_FLUSH_COMMANDS_BIT, 500000000ULL);
          glDeleteSync(indexHalfFence_[indexHalf_]);
          indexHalfFence_[indexHalf_] = nullptr;
        }
        indexRingOffset_ = indexHalf_ ? halfSize : 0u;
      }
      const size_t idxOff = indexRingOffset_;
      uint16_t* __restrict dst16 = reinterpret_cast<uint16_t*>(indexBufPtr_ + idxOff);
      const uint16_t* __restrict src16 = reinterpret_cast<const uint16_t*>(ptr);
      if (resetEnabled) {
        const uint16_t reset = static_cast<uint16_t>(regs[kRegResetIndex] & 0xFFFFu);
        for (uint32_t i = 0; i < indexCount; ++i) {
          const uint16_t idx = ByteSwap16(src16[i]);
          dst16[i] = (idx == reset) ? 0xFFFFu : idx;
        }
      } else {
        for (uint32_t i = 0; i < indexCount; ++i) {
          dst16[i] = ByteSwap16(src16[i]);
        }
      }
      indexRingOffset_ = (idxOff + idxBytes16 + 15u) & ~15u;
      const double dbTFb = sampleBreak ? sampleNowMs() : 0.0;
      if (sampleBreak) drawBreak_.fbIdxMs += (dbTFb - dbTProg) * 32.0;
      const auto* idxPtr = reinterpret_cast<const void*>(static_cast<uintptr_t>(idxOff));
      if (baseVertex != 0) {
        glDrawElementsBaseVertex(glTopo, static_cast<GLsizei>(indexCount), GL_UNSIGNED_SHORT,
                                 idxPtr, baseVertex);
      } else {
        glDrawElements(glTopo, static_cast<GLsizei>(indexCount), GL_UNSIGNED_SHORT, idxPtr);
      }
      if (sampleBreak) {
        const double tEnd = sampleNowMs();
        drawBreak_.glDrawMs += (tEnd - dbTFb) * 32.0;
        drawBreak_.callMs += (tEnd - dbT4) * 32.0;
        drawBreak_.fallbackDraws += 32u;
      }
      return true;
    }
  }

  // Build 32-bit index stream for indexed draws / quad / fan / line-loop expansion
  scratchIdx_.resize(indexCount);
  if (dmaIndexed) {
    const uint32_t elemBytes = wideIndices ? 4u : 2u;
    const uint8_t* ptr = resources_.PhysicalPtr(indexBase & kPhysicalMask, indexCount * elemBytes);
    if (!ptr) return false;
    (void)memory;
    if (wideIndices) {
      const auto* src = reinterpret_cast<const uint32_t*>(ptr);
      const uint32_t reset = regs[kRegResetIndex] & 0xFFFFFFu;
      for (uint32_t i = 0; i < indexCount; ++i) {
        const uint32_t idx = ByteSwap32(src[i]) & 0xFFFFFFu;
        scratchIdx_[i] = (resetEnabled && idx == reset) ? 0xFFFFFFFFu : idx;
      }
    } else {
      const auto* src = reinterpret_cast<const uint16_t*>(ptr);
      const uint32_t reset = regs[kRegResetIndex] & 0xFFFFu;
      for (uint32_t i = 0; i < indexCount; ++i) {
        const uint32_t idx = ByteSwap16(src[i]);
        scratchIdx_[i] = (resetEnabled && idx == reset) ? 0xFFFFFFFFu : idx;
      }
    }
  } else {
    for (uint32_t i = 0; i < indexCount; ++i) scratchIdx_[i] = i;
  }

  const uint32_t* drawIdx = scratchIdx_.data();
  uint32_t drawCount = indexCount;
  if (convertQuads) {
    expandedIdx_.clear();
    expandedIdx_.reserve((indexCount / 4u) * 6u);
    for (uint32_t i = 0; i + 3 < indexCount; i += 4) {
      const uint32_t t[6] = {scratchIdx_[i + 0], scratchIdx_[i + 1], scratchIdx_[i + 2],
                             scratchIdx_[i + 0], scratchIdx_[i + 2], scratchIdx_[i + 3]};
      expandedIdx_.insert(expandedIdx_.end(), t, t + 6);
    }
    drawIdx = expandedIdx_.data();
    drawCount = static_cast<uint32_t>(expandedIdx_.size());
  } else if (convertFan) {
    expandedIdx_.clear();
    if (indexCount >= 3) {
      expandedIdx_.reserve((indexCount - 2u) * 3u);
      for (uint32_t i = 1; i + 1 < indexCount; ++i) {
        const uint32_t t[3] = {scratchIdx_[0], scratchIdx_[i], scratchIdx_[i + 1]};
        expandedIdx_.insert(expandedIdx_.end(), t, t + 3);
      }
    }
    drawIdx = expandedIdx_.data();
    drawCount = static_cast<uint32_t>(expandedIdx_.size());
  } else if (convertLineLoop) {
    expandedIdx_ = scratchIdx_;
    if (indexCount >= 2) expandedIdx_.push_back(scratchIdx_[0]);
    drawIdx = expandedIdx_.data();
    drawCount = static_cast<uint32_t>(expandedIdx_.size());
  }
  if (drawCount == 0) return false;

  const size_t idxBytes = static_cast<size_t>(drawCount) * 4u;
  if (lastEbo_ != indexBuf_) {
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexBuf_);
    lastEbo_ = indexBuf_;
  }
  size_t idxOff = 0;
  if (indexBufPtr_ && idxBytes <= indexBufCap_ / 2u) {
    const size_t halfSize = indexBufCap_ / 2u;
    const size_t halfEnd = indexHalf_ ? indexBufCap_ : halfSize;
    if (indexRingOffset_ + idxBytes > halfEnd) {
      if (indexHalfFence_[indexHalf_]) glDeleteSync(indexHalfFence_[indexHalf_]);
      indexHalfFence_[indexHalf_] = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
      indexHalf_ ^= 1;
      if (indexHalfFence_[indexHalf_]) {
        glClientWaitSync(indexHalfFence_[indexHalf_], GL_SYNC_FLUSH_COMMANDS_BIT, 500000000ULL);
        glDeleteSync(indexHalfFence_[indexHalf_]);
        indexHalfFence_[indexHalf_] = nullptr;
      }
      indexRingOffset_ = indexHalf_ ? halfSize : 0u;
    }
    idxOff = indexRingOffset_;
    std::memcpy(indexBufPtr_ + idxOff, drawIdx, idxBytes);
    indexRingOffset_ = (idxOff + idxBytes + 15u) & ~15u;
  } else {
    if (idxBytes > indexBufCap_) {
      indexBufCap_ = std::max(idxBytes * 2u, indexBufCap_ * 2u);
      if (indexBufPtr_) {
        glUnmapBuffer(GL_ELEMENT_ARRAY_BUFFER);
        indexBufPtr_ = nullptr;
      }
      glBufferData(GL_ELEMENT_ARRAY_BUFFER, static_cast<GLsizeiptr>(indexBufCap_), nullptr,
                   GL_STREAM_DRAW);
      indexRingOffset_ = 0;
    } else if (indexRingOffset_ + idxBytes > indexBufCap_) {
      glBufferData(GL_ELEMENT_ARRAY_BUFFER, static_cast<GLsizeiptr>(indexBufCap_), nullptr,
                   GL_STREAM_DRAW);
      indexRingOffset_ = 0;
    }
    idxOff = indexRingOffset_;
    void* idxMapped = glMapBufferRange(GL_ELEMENT_ARRAY_BUFFER, static_cast<GLintptr>(idxOff),
                                       static_cast<GLsizeiptr>(idxBytes),
                                       GL_MAP_WRITE_BIT | GL_MAP_UNSYNCHRONIZED_BIT);
    if (idxMapped) {
      std::memcpy(idxMapped, drawIdx, idxBytes);
      glUnmapBuffer(GL_ELEMENT_ARRAY_BUFFER);
    } else {
      glBufferSubData(GL_ELEMENT_ARRAY_BUFFER, static_cast<GLintptr>(idxOff),
                      static_cast<GLsizeiptr>(idxBytes), drawIdx);
    }
    indexRingOffset_ = (idxOff + idxBytes + 15u) & ~15u;
  }
  const double dbTFb = sampleBreak ? sampleNowMs() : 0.0;
  if (sampleBreak) drawBreak_.fbIdxMs += (dbTFb - dbTProg) * 32.0;
  const auto* idxPtr = reinterpret_cast<const void*>(static_cast<uintptr_t>(idxOff));
  if (baseVertex != 0) {
    glDrawElementsBaseVertex(glTopo, static_cast<GLsizei>(drawCount), GL_UNSIGNED_INT, idxPtr,
                             baseVertex);
  } else {
    glDrawElements(glTopo, static_cast<GLsizei>(drawCount), GL_UNSIGNED_INT, idxPtr);
  }
  if (sampleBreak) {
    const double tEnd = sampleNowMs();
    drawBreak_.glDrawMs += (tEnd - dbTFb) * 32.0;
    drawBreak_.callMs += (tEnd - dbT4) * 32.0;
    drawBreak_.fallbackDraws += 32u;
  }
  return true;
}

void Gles3Backend::UploadUboPresent(const PresentParamsCpu& pp) {
  const size_t slot = (sizeof(pp) + uboAlign_ - 1u) & ~(uboAlign_ - 1u);
  uboRingOffset_ = (uboRingOffset_ + uboAlign_ - 1u) & ~(uboAlign_ - 1u);
  if (uboRingPtr_) {
    const size_t halfSize = uboRingSize_ / 2u;
    const size_t halfEnd = uboHalf_ ? uboRingSize_ : halfSize;
    if (uboRingOffset_ + slot > halfEnd) {
      if (uboHalfFence_[uboHalf_]) glDeleteSync(uboHalfFence_[uboHalf_]);
      uboHalfFence_[uboHalf_] = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
      uboHalf_ ^= 1;
      if (uboHalfFence_[uboHalf_]) {
        glClientWaitSync(uboHalfFence_[uboHalf_], GL_SYNC_FLUSH_COMMANDS_BIT, 500000000ULL);
        glDeleteSync(uboHalfFence_[uboHalf_]);
        uboHalfFence_[uboHalf_] = nullptr;
      }
      uboRingOffset_ = uboHalf_ ? halfSize : 0u;
      vsFloatsValid_ = false;
      psFloatsValid_ = false;
      boolsValid_ = false;
      drawConstValid_ = false;
    }
    const size_t off = uboRingOffset_;
    std::memcpy(uboRingPtr_ + off, &pp, sizeof(pp));
    uboRingOffset_ = off + slot;
    glBindBufferRange(GL_UNIFORM_BUFFER, 4, uboRing_, static_cast<GLintptr>(off),
                      static_cast<GLsizeiptr>(sizeof(pp)));
    return;
  }
  glBindBuffer(GL_UNIFORM_BUFFER, uboPresent_);
  glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof(pp), &pp);
  glBindBufferBase(GL_UNIFORM_BUFFER, 4, uboPresent_);
  glBindBuffer(GL_UNIFORM_BUFFER, 0);
}

bool Gles3Backend::ExecuteResolve(const uint32_t* regs) {
  const uint32_t control = regs[kRegCopyControl];
  const uint32_t destBase = regs[kRegCopyDestBase];
  const uint32_t destPitchReg = regs[kRegCopyDestPitch];
  const uint32_t destInfo = regs[kRegCopyDestInfo];
  const uint32_t surfaceInfo = regs[kRegSurfaceInfo];
  const uint32_t pitch = surfaceInfo & 0x3FFFu;
  if (pitch == 0) return false;

  const uint32_t copyDestPitch = destPitchReg & 0x3FFFu;
  const uint32_t copyDestHeight = (destPitchReg >> 16) & 0x3FFFu;

  const uint32_t tl = regs[kRegScissorTopLeft];
  const uint32_t br = regs[kRegScissorBottomRight];
  const uint32_t winOff = regs[kRegWindowOffset];
  const bool ignoreWinOff = (tl & 0x80000000u) != 0;
  const int32_t offX = ignoreWinOff ? 0 : (static_cast<int32_t>(winOff << 17) >> 17);
  const int32_t offY = ignoreWinOff ? 0 : (static_cast<int32_t>(winOff << 1) >> 17);
  const uint32_t x0 = static_cast<uint32_t>(std::max<int32_t>(0, static_cast<int32_t>(tl & 0x7FFFu) + offX));
  const uint32_t y0 = static_cast<uint32_t>(std::max<int32_t>(0, static_cast<int32_t>((tl >> 16) & 0x7FFFu) + offY));
  uint32_t x1 = static_cast<uint32_t>(std::max<int32_t>(0, static_cast<int32_t>(br & 0x7FFFu) + offX));
  uint32_t y1 = static_cast<uint32_t>(std::max<int32_t>(0, static_cast<int32_t>((br >> 16) & 0x7FFFu) + offY));
  if (x1 > pitch) x1 = pitch;
  if (x1 <= x0 || y1 <= y0 || x1 - x0 > 4096 || y1 - y0 > 4096) return false;

  const uint32_t sourceSelect = control & 7u;
  const uint32_t command = (control >> 20) & 3u;
  const bool colorClear = ((control >> 8) & 1u) != 0;
  const bool depthClear = ((control >> 9) & 1u) != 0;
  const bool fromDepth = (sourceSelect == 4u);
  const bool isCopy = (command != 3u && destBase != 0);

  const uint32_t colorInfos[4] = {
      regs[kRegColorInfo0], regs[kRegColorInfo1], regs[kRegColorInfo2], regs[kRegColorInfo3]};
  const uint32_t depthInfo = regs[kRegDepthInfo];

  // Look up the EDRAM source target. If the game already restored RB_SURFACE_INFO /
  // PA_SC_WINDOW_SCISSOR to 1280x720 before issuing a smaller resolve (e.g. BioShock's
  // 128x128 spotlight shadow depth resolves #11/#12 at ed=0x5a0/0x5b0 where RB_COPY_DEST_PITCH
  // is 128x128), prefer the most recently rendered target at that EDRAM base over creating
  // an empty dummy target at the restored 1280x720 surfaceInfo.
  const Gles3Resources::DepthTarget* srcDt = nullptr;
  const Gles3Resources::ColorTarget* srcCt = nullptr;
  if (isCopy) {
    if (fromDepth) {
      const auto* latestDt = resources_.LatestDepthTargetAt(depthInfo);
      if (latestDt && latestDt->pitch != pitch &&
          ((copyDestPitch > 0u && copyDestPitch <= latestDt->pitch) || latestDt->drawGen > 0)) {
        const auto* exactDt = resources_.DepthTargetFor(depthInfo, surfaceInfo);
        if (!exactDt || exactDt->drawGen == 0 ||
            (copyDestPitch > 0u && copyDestPitch <= latestDt->pitch && copyDestPitch < pitch)) {
          srcDt = latestDt;
        } else {
          srcDt = exactDt;
        }
      } else {
        srcDt = resources_.DepthTargetFor(depthInfo, surfaceInfo);
      }
    } else {
      const uint32_t info = colorInfos[sourceSelect < 4u ? sourceSelect : 0u];
      const auto* latestCt = resources_.LatestColorTargetAt(info);
      if (latestCt && latestCt->pitch != pitch &&
          ((copyDestPitch > 0u && copyDestPitch <= latestCt->pitch) || latestCt->drawGen > 0)) {
        const auto* exactCt = resources_.ColorTargetFor(info, surfaceInfo);
        if (!exactCt || exactCt->drawGen == 0 ||
            (copyDestPitch > 0u && copyDestPitch <= latestCt->pitch && copyDestPitch < pitch)) {
          srcCt = latestCt;
        } else {
          srcCt = exactCt;
        }
      } else {
        srcCt = resources_.ColorTargetFor(info, surfaceInfo);
      }
    }
  }

  const uint32_t effPitch =
      (srcDt && srcDt->pitch > 0) ? srcDt->pitch : ((srcCt && srcCt->pitch > 0) ? srcCt->pitch : pitch);
  const uint32_t effMsaa =
      (srcDt && srcDt->pitch > 0) ? srcDt->msaa : ((srcCt && srcCt->pitch > 0) ? srcCt->msaa : ((surfaceInfo >> 16) & 3u));
  const uint32_t effSurfInfo = (effPitch & 0x3FFFu) | ((effMsaa & 3u) << 16);

  if (x1 > effPitch) x1 = effPitch;
  if (copyDestPitch > 0u && x0 + copyDestPitch < x1) x1 = x0 + copyDestPitch;
  if (copyDestHeight > 0u && y0 + copyDestHeight < y1) y1 = y0 + copyDestHeight;
  if (srcDt && srcDt->rows > 0u && y1 > srcDt->rows) y1 = srcDt->rows;
  if (srcCt && srcCt->rows > 0u && y1 > srcCt->rows) y1 = srcCt->rows;
  if (x1 <= x0 || y1 <= y0) return false;

  const uint32_t width = x1 - x0;
  const uint32_t height = y1 - y0;

  if (effSurfInfo == surfaceInfo && resources_.EnsureRows(surfaceInfo, y1)) {
    for (uint32_t i = 0; i < 4; ++i) lastFboColor_[i] = 0;
    lastFboDepth_ = 0;
    drawFboBound_ = false;
    if (isCopy) {
      if (fromDepth) srcDt = resources_.DepthTargetFor(depthInfo, surfaceInfo);
      else srcCt = resources_.ColorTargetFor(colorInfos[sourceSelect < 4u ? sourceSelect : 0u], surfaceInfo);
    }
  }
  uint32_t targetW = 0, targetH = 0;
  float scaleX = 1.0f, scaleY = 1.0f;
  if (srcDt && srcDt->width > 0 && srcDt->height > 0 && srcDt->pitch > 0 && srcDt->rows > 0) {
    targetW = srcDt->width;
    targetH = srcDt->height;
    scaleX = static_cast<float>(targetW) / static_cast<float>(srcDt->pitch);
    scaleY = static_cast<float>(targetH) / static_cast<float>(srcDt->rows);
  } else if (srcCt && srcCt->width > 0 && srcCt->height > 0 && srcCt->pitch > 0 && srcCt->rows > 0) {
    targetW = srcCt->width;
    targetH = srcCt->height;
    scaleX = static_cast<float>(targetW) / static_cast<float>(srcCt->pitch);
    scaleY = static_cast<float>(targetH) / static_cast<float>(srcCt->rows);
  } else {
    resources_.TargetSize(effSurfInfo, 4, targetW, targetH, scaleX, scaleY);
  }

  const float hostX0 = static_cast<float>(x0) * scaleX;
  const float hostY0 = static_cast<float>(y0) * scaleY;
  const int32_t clampedX0 = std::max<int32_t>(0, static_cast<int32_t>(std::lround(hostX0)));
  const int32_t clampedY0 = std::max<int32_t>(0, static_cast<int32_t>(std::lround(hostY0)));
  const int32_t clampedX1 = std::min<int32_t>(
      static_cast<int32_t>(targetW), static_cast<int32_t>(std::lround(static_cast<float>(x1) * scaleX)));
  const int32_t clampedY1 = std::min<int32_t>(
      static_cast<int32_t>(targetH), static_cast<int32_t>(std::lround(static_cast<float>(y1) * scaleY)));
  const uint32_t hostW = static_cast<uint32_t>(std::max<int32_t>(1, clampedX1 - clampedX0));
  const uint32_t hostH = static_cast<uint32_t>(std::max<int32_t>(1, clampedY1 - clampedY0));

  const uint32_t fullGuestW = (copyDestPitch >= width && copyDestPitch <= 4096u) ? copyDestPitch : width;
  const uint32_t fullGuestH = (copyDestHeight >= height && copyDestHeight <= 4096u) ? copyDestHeight : height;
  const uint32_t fullHostW =
      (fullGuestW > width)
          ? std::max<uint32_t>(hostW, static_cast<uint32_t>(std::lround(static_cast<float>(fullGuestW) * scaleX)))
          : hostW;
  const uint32_t fullHostH =
      (fullGuestH > height)
          ? std::max<uint32_t>(hostH, static_cast<uint32_t>(std::lround(static_cast<float>(fullGuestH) * scaleY)))
          : hostH;

  // An EDRAM->host resolve only needs to run when the source has been drawn into
  // since the previous resolve with identical parameters. Clears also change the
  // source, so they invalidate the cached key below.
  const uint32_t drawsBeforeResolve = drawsSinceResolve_;
  ResolveKey key{};
  // Mask out post-copy clear bits (8..9) so a copy+clear resolve with 0 intervening draws
  // still matches an immediately preceding copy of the exact same unmodified EDRAM source.
  key.control = control & ~(3u << 8);
  key.destBase = destBase;
  key.destInfo = destInfo;
  key.surfaceInfo = effSurfInfo;
  key.tl = (x0 & 0x7FFFu) | ((y0 & 0x7FFFu) << 16);
  key.br = (x1 & 0x7FFFu) | ((y1 & 0x7FFFu) << 16);
  key.depthInfo = fromDepth ? depthInfo : 0u;
  key.frontbufferCandidate = (!fromDepth && width >= 480u && height >= 240u);
  if (!fromDepth) {
    key.colorInfo[0] = colorInfos[sourceSelect < 4u ? sourceSelect : 0u];
  }
  // Never skip a frontbuffer resolve: SetLastFrontbuffer() and resolved-texture
  // re-creation on guest writes must still run so present cannot show a stale surface.
  const bool skipCopy = isCopy && !key.frontbufferCandidate && drawsSinceResolve_ == 0 &&
                        lastResolveKey_ == key;
  if (skipCopy) {
    ++resolveStats_.skipped;
    if (resolveDumpActive_) {
      GLESLOG("RES-DUMP: SKIP depth=%d guest=%ux%u base=0x%08x draws=%u clr=%d/%d",
              fromDepth ? 1 : 0, width, height, destBase, drawsBeforeResolve,
              colorClear ? 1 : 0, depthClear ? 1 : 0);
    }
  }
  lastResolveKey_ = key;
  lastResolveKey_.valid = isCopy && (fromDepth ? !depthClear : !colorClear);
  drawsSinceResolve_ = 0;
  only3DMeshDrawsSinceResolve_ = true;

  bool didAny = false;

  // 1) Copy/resolve RT into GPU resolved texture
  if (!isCopy || skipCopy) {
    if (colorClear || depthClear) {
      FlushPendingResolve();
      sameDestResolveStreak_ = 0u;
      lastResolveDestBase_ = 0u;
      lastColorResolveSrcTex_ = 0u;
      refractChainValid_ = false;
      refractChainDraws_ = 0u;
    }
  }
  if (isCopy && !skipCopy) {
    GLuint srcTex = 0;
    uint32_t srcW = 1, srcH = 1;
    uint64_t srcDrawGen = 0;
    GLenum dstFmt = GL_RGBA8;
    if (fromDepth) {
      if (srcDt && srcDt->tex) {
        srcTex = srcDt->tex;
        srcW = srcDt->width;
        srcH = srcDt->height;
        srcDrawGen = srcDt->drawGen;
        // Match GL_DEPTH24_STENCIL8 so depth resolves use hardware glCopyImageSubData
        // instead of an FBO switch + fullscreen shader pass (5x/frame).
        dstFmt = GL_DEPTH24_STENCIL8;
      }
    } else {
      if (srcCt && srcCt->tex) {
        srcTex = srcCt->tex;
        srcW = srcCt->width;
        srcH = srcCt->height;
        srcDrawGen = srcCt->drawGen;
        dstFmt = srcCt->internalFormat;
      }
    }

    if (srcTex) {
      auto* dst = resources_.ResolvedFor(destBase, fullHostW, fullHostH, dstFmt, fromDepth);
      if (dst && dst->tex) {
        const uint32_t curWriteSeq = resources_.CurrentWriteSeq();
        const uint32_t prevGW = dst->guestWidth;
        const uint32_t prevGH = dst->guestHeight;
        const bool prevRb = dst->rbSwapped;
        const int32_t prevExp = dst->expBias;
        const uint8_t prevClamp = dst->clampMode;
        const uint32_t prevWriteSeq = dst->lastWriteSeq;
        dst->guestWidth = (dst->width == fullHostW) ? fullGuestW : std::max(dst->guestWidth, fullGuestW);
        dst->guestHeight = (dst->height == fullHostH) ? fullGuestH : std::max(dst->guestHeight, fullGuestH);
        dst->rbSwapped = !fromDepth && (((destInfo >> 24) & 1u) != 0);
        dst->lastWriteSeq = curWriteSeq;
        if (!fromDepth && width >= 480 && height >= 240) {
          resources_.SetLastFrontbuffer(dst);
        }

        float colorScale = 1.0f;
        float clampMode = 0.0f;
        int32_t expBias = 0;
        uint8_t clampModeI = 0;
        if (!fromDepth) {
          int32_t eb = static_cast<int32_t>((destInfo >> 16) & 0x3Fu);
          if (eb >= 32) eb -= 64;
          expBias = eb;
          colorScale = std::ldexp(1.0f, eb);
          const uint32_t destFmt = (destInfo >> 7) & 0x3Fu;
          const uint32_t destNum = (destInfo >> 13) & 7u;
          const bool isFloat = (destNum == 7u) || destFmt == 30u || destFmt == 31u ||
                               destFmt == 32u || destFmt == 36u || destFmt == 37u || destFmt == 38u;
          clampMode = isFloat ? 0.0f : (destNum == 0u ? 1.0f : (destNum == 1u ? 2.0f : 0.0f));
          clampModeI = isFloat ? 0u : (destNum == 0u ? 1u : (destNum == 1u ? 2u : 0u));
          // GL_RGBA8 is already hardware-clamped to [0, 1]; no deferred shader clamp needed
          // when expBias == 0 (avoids corrupting biased [-1, 1] consumers).
          if (dstFmt == GL_RGBA8 && expBias == 0 && clampModeI == 1u) {
            clampMode = 0.0f;
            clampModeI = 0u;
          }
          // Xenos 7e3 RTs (format 3 / 12) are already clamped to RGB in [0, 31.875] and A in [0, 1]
          // by fragment shader output clamping (flags.w). When resolved to UNORM with expBias <= -5
          // (scale <= 1/32, e.g. BioShock's 20 HDR/bloom ping-pong resolves), every texel maps into
          // [0, 0.996] so clamping is an exact no-op and direct glCopyImageSubData is bit-identical!
          if (srcCt && (srcCt->format == 3u || srcCt->format == 12u) &&
              clampModeI == 1u && expBias <= -5) {
            clampMode = 0.0f;
            clampModeI = 0u;
          }
        }

        // Hardware direct texture copy fast path (GLES 3.2 core glCopyImageSubData):
        // skips FBO switch, state invalidation, shader/UBO bind, and full-screen draw!
        // When resolving an unclamped GL_RGBA16F surface or biased surface to a clamped UNORM/SNORM
        // format, run ResolveCopyProgram so clamping happens BEFORE bilinear filtering & sampling.
        int32_t srcX0 = static_cast<int32_t>(std::lround(hostX0));
        int32_t srcY0 = static_cast<int32_t>(std::lround(hostY0));
        uint32_t copyW = hostW;
        uint32_t copyH = hostH;
        // On Xenos, BioShock issues scissor/height-cropped refraction resolves (e.g. 1280x432 or
        // 1280x520) into the full 1280x720 HDR scene-color texture (0x13f38000) whose lower rows
        // still contain stale unlit pre-light data from RESOLVE #4; refractive floor/water meshes
        // extending below y=520 then sample those unlit dark rows, creating a razor-sharp black
        // cutoff across the puddle! When resolving a full-sized GL_RGBA16F color target directly,
        // copy the full srcW x srcH surface so every pixel of the refraction texture is fresh.
        if (!fromDepth && !colorClear && !depthClear && dstFmt == GL_RGBA16F &&
            srcW == dst->width && srcH == dst->height &&
            (srcX0 != 0 || srcY0 != 0 || copyW != srcW || copyH != srcH)) {
          srcX0 = 0;
          srcY0 = 0;
          copyW = srcW;
          copyH = srcH;
        }
        const int32_t dstX = (srcX0 >= 0 && static_cast<uint32_t>(srcX0) + copyW <= dst->width)
                                 ? srcX0
                                 : 0;
        const int32_t dstY = (srcY0 >= 0 && static_cast<uint32_t>(srcY0) + copyH <= dst->height)
                                 ? srcY0
                                 : 0;
        const bool boundsOk = srcX0 >= 0 && srcY0 >= 0 &&
            static_cast<uint32_t>(srcX0) + copyW <= srcW &&
            static_cast<uint32_t>(srcY0) + copyH <= srcH &&
            dstX >= 0 && dstY >= 0 &&
            static_cast<uint32_t>(dstX) + copyW <= dst->width &&
            static_cast<uint32_t>(dstY) + copyH <= dst->height;
        if (dstX != 0 || dstY != 0) {
          static std::atomic<uint32_t> s_subrectLogs{0};
          if (s_subrectLogs.fetch_add(1, std::memory_order_relaxed) < 8u) {
            GLESLOG("BS1-SUBRECT-RESOLVE: base=0x%08x src=(%d,%d)+%ux%u -> dst=(%d,%d) in %ux%u",
                    destBase, srcX0, srcY0, copyW, copyH, dstX, dstY, dst->width, dst->height);
          }
        }

        const bool needShaderClamp =
            !fromDepth && clampModeI != 0u && (dstFmt == GL_RGBA16F || expBias != 0);
        const bool canDirectCopy = boundsOk && !needShaderClamp;
        if (diagFile_) {
          std::fprintf(static_cast<FILE*>(diagFile_),
                       "RESOLVE #%u fromD=%d src=%ux%u(fmt=0x%x) dst=0x%08x dstInfo=0x%08x "
                       "exp=%d clamp=%u direct=%d clr=%d/%d draws=%u "
                       "tl=(%u,%u) br=(%u,%u) copy=(%d,%d)+%ux%u->(%d,%d) in %ux%u woff=0x%x pitch=0x%x\n",
                       frameResolves_ + 1u, fromDepth ? 1 : 0, srcW, srcH,
                       static_cast<unsigned>(dstFmt), destBase, destInfo, expBias, clampModeI,
                       canDirectCopy ? 1 : 0, colorClear ? 1 : 0, depthClear ? 1 : 0,
                       drawsBeforeResolve, x0, y0, x1, y1, srcX0, srcY0, copyW, copyH, dstX, dstY,
                       dst->width, dst->height, winOff, destPitchReg);
        }

        // If this exact (srcTex, srcX0, srcY0, copyW, copyH) was ALREADY copied into dst->tex
        // and srcTex has received zero draws/clears since then (e.g. #49 after 19 bloom draws into
        // other targets), skip the redundant glCopyImageSubData!
        const bool sameUnmodifiedSrc =
            canDirectCopy && prevGW != 0 && dst->lastSrcTex == srcTex &&
            dst->lastSrcDrawGen == srcDrawGen && dst->lastSrcX0 == srcX0 &&
            dst->lastSrcY0 == srcY0 && dst->lastHostW == copyW && dst->lastHostH == copyH &&
            prevWriteSeq == curWriteSeq &&
            (!pendingResolve_.valid || pendingResolve_.dstTex != dst->tex);
        if (sameUnmodifiedSrc) {
          ++resolveStats_.skipped;
          dst->expBias = fromDepth ? 0 : expBias;
          dst->clampMode = fromDepth ? 0 : clampModeI;
          if (dst->guestWidth != prevGW || dst->guestHeight != prevGH ||
              dst->rbSwapped != prevRb || dst->expBias != prevExp || dst->clampMode != prevClamp) {
            ++resolveGen_;
          }
          didAny = true;
        } else {
        if (fromDepth) ++resolveStats_.depth;
        else ++resolveStats_.color;
        resolveStats_.pixels += static_cast<uint64_t>(copyW) * copyH;
        ++frameResolves_;
        if (resolveDumpActive_) {
          GLESLOG("RES-DUMP: #%u depth=%d src=%ux%u dst=%ux%u guest=%ux%u fmt=0x%x base=0x%08x edram=0x%x draws=%u clr=%d/%d direct=%d",
                  frameResolves_, fromDepth ? 1 : 0, srcW, srcH, copyW, copyH, width, height,
                  dstFmt, destBase,
                  fromDepth ? (depthInfo & 0xFFFu) : (colorInfos[sourceSelect < 4u ? sourceSelect : 0u] & 0xFFFu),
                  drawsBeforeResolve, colorClear ? 1 : 0, depthClear ? 1 : 0, canDirectCopy ? 1 : 0);
        }

        if (canDirectCopy) {
          dst->expBias = fromDepth ? 0 : expBias;
          dst->clampMode = fromDepth ? 0 : clampModeI;
          dst->lastSrcTex = srcTex;
          dst->lastSrcDrawGen = srcDrawGen;
          dst->lastSrcX0 = srcX0;
          dst->lastSrcY0 = srcY0;
          dst->lastHostW = copyW;
          dst->lastHostH = copyH;
          if (prevGW == 0 || dst->guestWidth != prevGW || dst->guestHeight != prevGH ||
              dst->rbSwapped != prevRb || dst->expBias != prevExp || dst->clampMode != prevClamp) {
            ++resolveGen_;
          }
          // Sibling coplanar refractive water-tile resolve coalescing:
          // Always execute the FIRST full-screen GL_RGBA16F refraction resolve immediately so dst
          // contains THIS frame's fresh lit opaque scene. Subsequent resolves to the SAME
          // (destBase, srcTex) after only opaque sibling draws with the exact same VS are deferred
          // into pendingResolve_ and lazily flushed if a different shader samples destBase (or
          // superseded when a later full resolve to the same destBase executes)!
          const bool isFullHdrRefractCopy =
              !fromDepth && !colorClear && !depthClear && dstFmt == GL_RGBA16F &&
              srcX0 == 0 && srcY0 == 0 && dstX == 0 && dstY == 0 &&
              copyW == dst->width && copyH == dst->height &&
              srcW == dst->width && srcH == dst->height;
          const bool canDeferSibling =
              isFullHdrRefractCopy && refractChainValid_ && refractChainDraws_ > 0u &&
              refractChainDstBase_ == destBase && refractChainSrcTex_ == srcTex;
          if (canDeferSibling) {
            pendingResolve_.valid = true;
            pendingResolve_.srcTex = srcTex;
            pendingResolve_.dstTex = dst->tex;
            pendingResolve_.destBase = destBase;
            pendingResolve_.srcX0 = srcX0;
            pendingResolve_.srcY0 = srcY0;
            pendingResolve_.hostW = copyW;
            pendingResolve_.hostH = copyH;
            refractChainDraws_ = 0u;
            ++sameDestResolveStreak_;
            ++resolveStats_.skipped;
            didAny = true;
          } else {
          if (isFullHdrRefractCopy && pendingResolve_.valid &&
              pendingResolve_.destBase == destBase && pendingResolve_.dstTex == dst->tex) {
            // This full-surface resolve completely overwrites the deferred copy to the same dst.
            pendingResolve_.valid = false;
          } else {
            FlushPendingResolve();
          }
          if (isFullHdrRefractCopy) {
            lastResolveDestBase_ = destBase;
            lastColorResolveSrcTex_ = srcTex;
            sameDestResolveStreak_ = 1u;
            refractChainDstBase_ = destBase;
            refractChainSrcTex_ = srcTex;
            refractChainVs_ = 0u;
            refractChainDraws_ = 0u;
            refractChainValid_ = true;
          } else {
            lastResolveDestBase_ = 0u;
            lastColorResolveSrcTex_ = 0u;
            sameDestResolveStreak_ = 0u;
            refractChainValid_ = false;
            refractChainDraws_ = 0u;
          }
          ++resolveStats_.directCopy;
          if (gpuProfActive_) {
            using clk = std::chrono::steady_clock;
            auto nowMs = []() {
              return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
            };
            glFinish();
            const double tBeforeCopy = nowMs();
            const double drawMs = tBeforeCopy - gpuProfLastStampMs_;
            glCopyImageSubData(srcTex, GL_TEXTURE_2D, 0, srcX0, srcY0, 0,
                               dst->tex, GL_TEXTURE_2D, 0, dstX, dstY, 0,
                               static_cast<GLsizei>(copyW), static_cast<GLsizei>(copyH), 1);
            glFinish();
            const double tAfterCopy = nowMs();
            const double copyMs = tAfterCopy - tBeforeCopy;
            gpuProfTotalDrawMs_ += drawMs;
            gpuProfTotalCopyMs_ += copyMs;
            gpuProfLastStampMs_ = tAfterCopy;
            GLESLOG("GPU-PROF: #%02u %s %ux%u(g=%ux%u tl=%u,%u off=0x%x pitch=0x%x) fmt=0x%x base=0x%08x ed=0x%x | draws=%u(rect=%u idx=%u at=%u sk=%u vrs=%u) tex=%u(slow=%u srgb=%u) | drawGpu=%.2fms copyGpu=%.2fms lastPs=%016llx(len=%u)",
                    frameResolves_, fromDepth ? "D" : "C", copyW, copyH, width, height, x0, y0,
                    regs[0x2316u], destPitchReg, dstFmt, destBase,
                    fromDepth ? (depthInfo & 0xFFFu) : (colorInfos[sourceSelect < 4u ? sourceSelect : 0u] & 0xFFFu),
                    gpuProfPassDraws_, gpuProfPassRects_, gpuProfPassIndices_,
                    gpuProfPassAlphaTest_, gpuProfPassShaderKill_, gpuProfPassVrsDraws_,
                    gpuProfPassFetches_, gpuProfPassAdjSlow_, gpuProfPassSrgb_,
                    drawMs, copyMs, static_cast<unsigned long long>(gpuProfPassLastPs_),
                    gpuProfPassMaxPsLen_);
            gpuProfPassDraws_ = 0;
            gpuProfPassIndices_ = 0;
            gpuProfPassRects_ = 0;
            gpuProfPassFetches_ = 0;
            gpuProfPassAdjSlow_ = 0;
            gpuProfPassSrgb_ = 0;
            gpuProfPassAlphaTest_ = 0;
            gpuProfPassShaderKill_ = 0;
            gpuProfPassVrsDraws_ = 0;
            gpuProfPassLastPs_ = 0;
            gpuProfPassLastVs_ = 0;
            gpuProfPassMaxPsLen_ = 0;
          } else {
            glCopyImageSubData(srcTex, GL_TEXTURE_2D, 0, srcX0, srcY0, 0,
                               dst->tex, GL_TEXTURE_2D, 0, dstX, dstY, 0,
                               static_cast<GLsizei>(copyW), static_cast<GLsizei>(copyH), 1);
          }
          didAny = true;
          }
        } else {
          FlushPendingResolve();
          lastResolveDestBase_ = 0u;
          lastColorResolveSrcTex_ = 0u;
          sameDestResolveStreak_ = 0u;
          refractChainValid_ = false;
          refractChainDraws_ = 0u;
          SetShadingRate(0x96A6u);
          ++resolveGen_;
          dst->lastSrcTex = 0;
          if (fromDepth && dst->internalFormat == GL_DEPTH24_STENCIL8) {
            dst = resources_.ResolvedFor(destBase, hostW, hostH, GL_R32F, true);
            if (!dst || !dst->tex) return false;
          }
          dst->expBias = 0;
          dst->clampMode = 0;
          UnbindTexturesMatching(dst->tex);
          drawFboBound_ = false;
          stateDirty_ = true;
          lastProg_ = 0;
          glBindFramebuffer(GL_FRAMEBUFFER, resolveFbo_);
          glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, dst->tex, 0);
          glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_TEXTURE_2D, 0, 0);
          const GLenum db = GL_COLOR_ATTACHMENT0;
          glDrawBuffers(1, &db);
          // Discard previous dst->tex contents only on full-surface overwrites so sub-rect resolves
          // preserve untouched regions of dst->tex.
          if (dstX == 0 && dstY == 0 && copyW == dst->width && copyH == dst->height) {
            glInvalidateFramebuffer(GL_FRAMEBUFFER, 1, &db);
          }

          glDisable(GL_SCISSOR_TEST);
          glDisable(GL_DEPTH_TEST);
          glDisable(GL_STENCIL_TEST);
          glDisable(GL_CULL_FACE);
          glDisablei(GL_BLEND, 0);
          glColorMaski(0, GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
          glViewport(dstX, dstY, static_cast<GLsizei>(copyW), static_cast<GLsizei>(copyH));

          PresentParamsCpu pp{};
          pp.uvRect[0] = static_cast<float>(srcX0) / static_cast<float>(srcW);
          pp.uvRect[1] = static_cast<float>(srcY0) / static_cast<float>(srcH);
          pp.uvRect[2] = static_cast<float>(copyW) / static_cast<float>(srcW);
          pp.uvRect[3] = static_cast<float>(copyH) / static_cast<float>(srcH);
          pp.params[0] = 0.0f;
          pp.params[1] = colorScale;
          pp.params[2] = clampMode;
          pp.params[3] = fromDepth ? 1.0f : 0.0f;
          UploadUboPresent(pp);

          // GL_DEPTH24_STENCIL8 is NOT linear-filterable in GLES 3.2 (binding GL_LINEAR makes it
          // incomplete -> returns 0.0 for all shadow/depth resolves!). Always use NEAREST for depth.
          const GLuint resolveSmp =
              fromDepth ? resources_.NearestClampSampler() : resources_.LinearClampSampler();
          glActiveTexture(GL_TEXTURE0);
          glBindTexture(GL_TEXTURE_2D, srcTex);
          glBindSampler(0, resolveSmp);
          boundTex_[0] = srcTex;
          boundTexTarget_[0] = GL_TEXTURE_2D;
          boundSampler_[0] = resolveSmp;

          glUseProgram(shaders_.ResolveCopyProgram());
          glBindVertexArray(emptyVao_);
          glDrawArrays(GL_TRIANGLES, 0, 3);
          didAny = true;
        }
        }
      }
    }
  }

  // 2) Color & Depth/stencil clear (combined into a single FBO pass when both targets match size)
  const int32_t cx0 = static_cast<int32_t>(std::lround(hostX0));
  const int32_t cy0 = static_cast<int32_t>(std::lround(hostY0));
  const int32_t cx1 = static_cast<int32_t>(std::lround(static_cast<float>(x1) * scaleX));
  const int32_t cy1 = static_cast<int32_t>(std::lround(static_cast<float>(y1) * scaleY));

  auto decodeClearDepth = [&]() -> float {
    const uint32_t v = regs[kRegCopyDepthClear];
    const bool isFloat24 = ((depthInfo >> 16) & 1u) != 0;
    const uint32_t raw24 = v >> 8;
    if (isFloat24) {
      if (raw24 == 0) return 0.0f;
      if (raw24 >= 0xFFFFFFu) return 1.0f;
      const uint32_t exp = raw24 >> 20;
      const uint32_t mant = raw24 & 0xFFFFFu;
      if (exp == 0) return static_cast<float>(mant) / 17179869184.0f;
      const uint32_t fbits = ((exp + 112u) << 23) | (mant << 3);
      float f = 1.0f;
      std::memcpy(&f, &fbits, 4);
      return f;
    }
    return static_cast<float>(raw24) / 16777215.0f;
  };

  const uint32_t clearMsaa = (surfaceInfo >> 16) & 3u;
  const Gles3Resources::ColorTarget* clearCt = nullptr;
  if (colorClear) {
    clearCt = resources_.PrimaryColorTargetAt(colorInfos[0], pitch, clearMsaa);
    if (!clearCt) clearCt = resources_.ColorTargetFor(colorInfos[0], surfaceInfo);
  }
  const Gles3Resources::DepthTarget* clearDt = nullptr;
  if (depthClear) {
    clearDt = resources_.PrimaryDepthTargetAt(depthInfo, pitch, clearMsaa);
    if (!clearDt) clearDt = resources_.DepthTargetFor(depthInfo, surfaceInfo);
  }
  if (clearCt && !clearCt->tex) clearCt = nullptr;
  if (clearDt && !clearDt->tex) clearDt = nullptr;

  // Bind clear target(s) directly on drawFbo_ instead of switching to resolveFbo_ so the clear
  // is fused into the start of the upcoming drawFbo_ render pass in Adreno/Mali GMEM (eliminating
  // standalone clear-pass GMEM->DRAM flushes and DRAM->GMEM reloads).
  auto bindDrawFboForClear = [&](GLuint wantColor, GLuint wantDepth, bool keepMatchingOther) {
    if (!drawFboBound_) {
      glBindFramebuffer(GL_FRAMEBUFFER, drawFbo_);
      drawFboBound_ = true;
    }
    GLuint newColor0 = wantColor;
    GLuint newDepth = wantDepth;
    if (keepMatchingOther) {
      if (!newColor0 && wantDepth && clearDt) {
        const auto* matchCt = resources_.ColorTargetFor(colorInfos[0], surfaceInfo);
        if (matchCt && matchCt->tex && matchCt->tex == lastFboColor_[0] &&
            matchCt->width == clearDt->width && matchCt->height == clearDt->height) {
          newColor0 = lastFboColor_[0];
        }
      }
      if (!newDepth && wantColor && clearCt) {
        const auto* matchDt = resources_.DepthTargetFor(depthInfo, surfaceInfo);
        if (matchDt && matchDt->tex && matchDt->tex == lastFboDepth_ &&
            matchDt->width == clearCt->width && matchDt->height == clearCt->height) {
          newDepth = lastFboDepth_;
        }
      }
    }
    bool colorChanged = (lastFboColor_[0] != newColor0) || (lastFboColor_[1] != 0) ||
                        (lastFboColor_[2] != 0) || (lastFboColor_[3] != 0);
    if (colorChanged) {
      if (lastFboColor_[0] != newColor0) {
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, newColor0, 0);
        lastFboColor_[0] = newColor0;
      }
      for (uint32_t i = 1; i < 4; ++i) {
        if (lastFboColor_[i] != 0) {
          glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0 + i, GL_TEXTURE_2D, 0, 0);
          lastFboColor_[i] = 0;
        }
      }
      const GLenum db[4] = {
          static_cast<GLenum>(newColor0 ? GL_COLOR_ATTACHMENT0 : GL_NONE),
          GL_NONE, GL_NONE, GL_NONE};
      glDrawBuffers(4, db);
    }
    if (lastFboDepth_ != newDepth) {
      glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_TEXTURE_2D, newDepth,
                             0);
      lastFboDepth_ = newDepth;
    }
  };

  auto setClearScissor = [&]() {
    // When clearing from the target origin (x0 == 0, y0 == 0), disable scissor test so oversized
    // padded host targets (e.g. 420x420 for 384x384 shadow, 240x270 for 240x138 bloom) execute a
    // hardware full-attachment fast-clear in GMEM instead of forcing Adreno to load old DRAM tiles.
    if (x0 == 0u && y0 == 0u) {
      if (lastScissorEnabled_) {
        glDisable(GL_SCISSOR_TEST);
        lastScissorEnabled_ = false;
      }
      return;
    }
    if (!lastScissorEnabled_) {
      glEnable(GL_SCISSOR_TEST);
      lastScissorEnabled_ = true;
    }
    const int32_t sw = std::max(0, cx1 - cx0);
    const int32_t sh = std::max(0, cy1 - cy0);
    if (lastScissor_[0] != cx0 || lastScissor_[1] != cy0 || lastScissor_[2] != sw ||
        lastScissor_[3] != sh) {
      glScissor(cx0, cy0, sw, sh);
      lastScissor_[0] = cx0;
      lastScissor_[1] = cy0;
      lastScissor_[2] = sw;
      lastScissor_[3] = sh;
    }
  };

  if (clearCt && clearDt && clearCt->width == clearDt->width && clearCt->height == clearDt->height) {
    ++clearCt->drawGen;
    ++clearDt->drawGen;
    UnbindTexturesMatching(clearCt->tex);
    UnbindTexturesMatching(clearDt->tex);
    bindDrawFboForClear(clearCt->tex, clearDt->tex, false);
    setClearScissor();
    glColorMaski(0, GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    lastColorMask_ = ~0u;
    glDepthMask(GL_TRUE);
    glStencilMask(0xFFu);
    lastDepthCtrl_ = ~0u;
    lastStencilRef_ = ~0u;
    const uint32_t cv = regs[kRegCopyColorClear];
    glClearColor(((cv >> 16) & 0xFFu) / 255.0f, ((cv >> 8) & 0xFFu) / 255.0f,
                 (cv & 0xFFu) / 255.0f, ((cv >> 24) & 0xFFu) / 255.0f);
    glClearDepthf(decodeClearDepth());
    glClearStencil(static_cast<GLint>(regs[kRegCopyDepthClear] & 0xFFu));
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    didAny = true;
  } else {
    if (clearCt) {
      ++clearCt->drawGen;
      UnbindTexturesMatching(clearCt->tex);
      bindDrawFboForClear(clearCt->tex, 0, true);
      setClearScissor();
      glColorMaski(0, GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
      lastColorMask_ = ~0u;
      const uint32_t v = regs[kRegCopyColorClear];
      glClearColor(((v >> 16) & 0xFFu) / 255.0f, ((v >> 8) & 0xFFu) / 255.0f,
                   (v & 0xFFu) / 255.0f, ((v >> 24) & 0xFFu) / 255.0f);
      glClear(GL_COLOR_BUFFER_BIT);
      didAny = true;
    }

    if (clearDt) {
      ++clearDt->drawGen;
      UnbindTexturesMatching(clearDt->tex);
      bindDrawFboForClear(0, clearDt->tex, true);
      setClearScissor();
      glDepthMask(GL_TRUE);
      glStencilMask(0xFFu);
      lastDepthCtrl_ = ~0u;
      lastStencilRef_ = ~0u;
      glClearDepthf(decodeClearDepth());
      glClearStencil(static_cast<GLint>(regs[kRegCopyDepthClear] & 0xFFu));
      glClear(GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
      didAny = true;
    }
  }

  return didAny;
}

void Gles3Backend::ExecutePresent(uint32_t fbAddr, uint32_t fbWidth, uint32_t fbHeight,
                                  bool useLanczos, bool letterbox, bool vsync,
                                  const uint32_t* gammaLut, uint64_t gammaVersion, bool hasGamma) {
  FlushPendingResolve();
  SetShadingRate(0x96A6u);
  UpdatePendingSurface();
  if (surface_ == EGL_NO_SURFACE) return;

  if (vsync != currentVsync_) {
    currentVsync_ = vsync;
    eglSwapInterval(display_, vsync ? 1 : 0);
  }

  const Gles3Resources::Resolved* fb = resources_.ResolvedAt(fbAddr);
  if (!fb) fb = resources_.LastFrontbuffer();
  if (!fb || !fb->tex) return;

  if (hasGamma && gammaLut) {
    resources_.UpdateGammaLut(gammaLut, gammaVersion);
  }

  EGLint winW = static_cast<EGLint>(surfaceWidth_.load(std::memory_order_relaxed));
  EGLint winH = static_cast<EGLint>(surfaceHeight_.load(std::memory_order_relaxed));
  if (winW <= 0 || winH <= 0) {
    eglQuerySurface(display_, surface_, EGL_WIDTH, &winW);
    eglQuerySurface(display_, surface_, EGL_HEIGHT, &winH);
  }
  if (winW <= 0 || winH <= 0) return;

  drawFboBound_ = false;
  stateDirty_ = true;
  lastProg_ = 0;
  glBindFramebuffer(GL_FRAMEBUFFER, 0);
  glDisable(GL_SCISSOR_TEST);
  glDisable(GL_DEPTH_TEST);
  glDisable(GL_STENCIL_TEST);
  glDisable(GL_CULL_FACE);
  glDisablei(GL_BLEND, 0);
  glColorMaski(0, GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
  // Compute aspect-preserving letterbox viewport
  GLint vpX = 0, vpY = 0, vpW = winW, vpH = winH;
  if (letterbox) {
    const float srcAspect = (fbWidth > 0 && fbHeight > 0)
                                ? (static_cast<float>(fbWidth) / static_cast<float>(fbHeight))
                                : (16.0f / 9.0f);
    const float dstAspect = static_cast<float>(winW) / static_cast<float>(winH);
    if (dstAspect > srcAspect) {
      vpW = std::max<GLint>(1, static_cast<GLint>(std::lround(winH * srcAspect)));
      vpX = (winW - vpW) / 2;
    } else if (dstAspect < srcAspect) {
      vpH = std::max<GLint>(1, static_cast<GLint>(std::lround(winW / srcAspect)));
      vpY = (winH - vpH) / 2;
    }
  }
  if (vpX > 0 || vpY > 0 || vpW < winW || vpH < winH) {
    // Clear only the letterbox bars, not the whole window: the present quad covers
    // the centre viewport anyway, so a full-window clear is wasted bandwidth.
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glEnable(GL_SCISSOR_TEST);
    const GLint right = vpX + vpW;
    const GLint top = vpY + vpH;
    if (vpY > 0) {
      glScissor(0, 0, winW, vpY);                 // bottom bar
      glClear(GL_COLOR_BUFFER_BIT);
      glScissor(0, top, winW, winH - top);        // top bar
      glClear(GL_COLOR_BUFFER_BIT);
    }
    if (vpX > 0) {
      glScissor(0, vpY, vpX, vpH);                // left bar
      glClear(GL_COLOR_BUFFER_BIT);
      glScissor(right, vpY, winW - right, vpH);   // right bar
      glClear(GL_COLOR_BUFFER_BIT);
    }
    glDisable(GL_SCISSOR_TEST);
  }
  glViewport(vpX, vpY, vpW, vpH);

  PresentParamsCpu pp{};
  pp.uvRect[0] = 0.0f;
  pp.uvRect[1] = 0.0f;
  pp.uvRect[2] = 1.0f;
  pp.uvRect[3] = 1.0f;
  pp.params[0] = resources_.HasGammaLut() ? 1.0f : 0.0f;
  pp.params[1] = static_cast<float>(fb->width);
  pp.params[2] = static_cast<float>(fb->height);
  // Exponent bias deferred from a fast-path resolve; present does not go through
  // textureAdjust(), so apply it here before the final clamp.
  pp.params[3] = static_cast<float>(fb->expBias);

  UploadUboPresent(pp);

  glActiveTexture(GL_TEXTURE0);
  glBindTexture(GL_TEXTURE_2D, fb->tex);
  if (fb->hwSwizzle != 0x688u) {
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_R, GL_RED);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_G, GL_GREEN);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_B, GL_BLUE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_A, GL_ALPHA);
    fb->hwSwizzle = 0x688u;
  }
  glBindSampler(0, resources_.LinearClampSampler());
  boundTex_[0] = fb->tex;
  boundTexTarget_[0] = GL_TEXTURE_2D;
  boundSampler_[0] = resources_.LinearClampSampler();

  glActiveTexture(GL_TEXTURE1);
  glBindTexture(GL_TEXTURE_2D, resources_.GammaTexture());
  glBindSampler(1, resources_.LinearClampSampler());
  boundTex_[1] = resources_.GammaTexture();
  boundTexTarget_[1] = GL_TEXTURE_2D;
  boundSampler_[1] = resources_.LinearClampSampler();

  // Use Lanczos2 when upscaling or explicitly requested; bilinear when downscaling >= 1.05x.
  const bool isDownscaling = (static_cast<int>(fb->width) > vpW + 4) ||
                             (static_cast<int>(fb->height) > vpH + 4);
  const GLuint prog = (useLanczos && !isDownscaling) ? shaders_.PresentLanczosProgram()
                                                     : shaders_.PresentBilinearProgram();
  glUseProgram(prog);
  glBindVertexArray(emptyVao_);
  if (gpuProfActive_) {
    using clk = std::chrono::steady_clock;
    auto nowMs = []() {
      return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
    };
    glFinish();
    const double t0 = nowMs();
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glFinish();
    const double t1 = nowMs();
    eglSwapBuffers(display_, surface_);
    const double t2 = nowMs();
    GLESLOG("GPU-PROF: PRESENT %dx%d (fb=%ux%u lanczos=%d) tailDraw=%.2fms presGpu=%.2fms swap=%.2fms",
            vpW, vpH, fb->width, fb->height, (useLanczos && !isDownscaling) ? 1 : 0,
            t0 - gpuProfLastStampMs_, t1 - t0, t2 - t1);
  } else {
    glDrawArrays(GL_TRIANGLES, 0, 3);
    eglSwapBuffers(display_, surface_);
  }
  g_android_custom_present_count.fetch_add(1, std::memory_order_relaxed);
  if (diagFile_) {
    std::fprintf(static_cast<FILE*>(diagFile_), "=== PRESENT fb=0x%08x (%ux%u exp=%d rb=%d) ===\n",
                 fbAddr, fb->width, fb->height, fb->expBias, fb->rbSwapped ? 1 : 0);
    std::fclose(static_cast<FILE*>(diagFile_));
    diagFile_ = nullptr;
    GLESLOG("BS1-DUMP complete (%u draws written to bs1_frame.txt)", diagDrawIdx_);
  }
}

}  // namespace bs1::renderer::gles3
