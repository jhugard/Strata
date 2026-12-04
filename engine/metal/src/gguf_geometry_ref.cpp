// metal/src/gguf_geometry_ref.cpp - gguf::type_geometry from main's ref_quant table (every type the Qwen / DeepSeek engines
// read).  Part of mtl_rt; the standalone hy4-flash binary links hy4flash_gguf/gguf_geometry_own.cpp instead (gguf_geometry.h).
#include "gguf_geometry.h"

#include "ref_quant.h"

#include <string_view>

namespace gguf {

bool type_geometry(int type, uint64_t& block_elems, uint64_t& block_bytes) {
    // A file the user pointed the engine at is untrusted input, and the gguf_lite reader asks this question
    // about every tensor id in it before it can refuse the file.  ref::block_bytes answers an id its switch does
    // not know by printing and calling exit(2), which lets a four-byte number in a GGUF end the process that is
    // loading it - so the id is gated here first.  ref::type_name is the same table's naming pass and names
    // exactly the ids block_bytes sizes; "?" is what no real type yields, meaning "this build has no
    // dequantizer for it", which is what the header asks us to report.  If a type is ever added to block_bytes
    // without also being named, this refuses it: a load that fails with a named type in its message, rather than
    // a process that dies.
    if (std::string_view(ref::type_name(type)) == "?") return false;
    block_elems = (uint64_t) ref::block_elems(type);
    block_bytes = (uint64_t) ref::block_bytes(type);
    return true;
}

}  // namespace gguf
