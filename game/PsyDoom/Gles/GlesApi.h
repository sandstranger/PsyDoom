#pragma once

//------------------------------------------------------------------------------------------------------------------------------------------
// Includes the OpenGL ES 3.2 and 2.0 API (and the extensions) for the GLES renderer: the 'glad' loader (third_party_libs/glad).
// 'khrplatform.h' provides the 'khronos_xxx' types it uses (the loader includes it itself as well).
// The Android NDK has it in the sysroot, SDL comes with a copy of it for the other platforms.
//------------------------------------------------------------------------------------------------------------------------------------------
#if PSYDOOM_GLES_RENDERER

#if defined(ANDROID) || __has_include(<KHR/khrplatform.h>)
    #include <KHR/khrplatform.h>
#else
    #include <SDL_opengles2_khrplatform.h>
#endif

#include <glad/glad.h>

#endif  // #if PSYDOOM_GLES_RENDERER
