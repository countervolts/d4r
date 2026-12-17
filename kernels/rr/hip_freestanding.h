// HIP's device headers without a C++ standard library: the Windows model builder's own HIP compiler
// (packaging/build_rr_hip.py: -D__HIPCC_RTC__ -nostdlibinc -nostdinc++ -include hip_freestanding.h) runs
// on machines without Visual Studio, whose headers clang otherwise includes. hipRTC's header mode leaves out what the
// translated stages (glsl_hip.h) use besides: the warp functions and their device-library declarations (the same
// builtins the full headers call, so the code objects do not change).
#pragma once
#include <hip/hip_runtime.h>
#include <hip/amd_detail/device_library_decls.h>
#include <hip/amd_detail/amd_warp_functions.h>
