#include "ggml-cpu.h"
#include "llama-context.h"
#include <stdexcept>

namespace haste {
// Version-bound adapter: llama.cpp exposes no public context backend accessor.
// Reference CPU kernels avoid shape-dependent split-KV and tiled attention paths.
void configure_reference_cpu(llama_context *ctx) {
    auto scheduler = ctx->get_sched();
    bool found = false;
    for (int i = 0; i < ggml_backend_sched_get_n_backends(scheduler); ++i) {
        auto backend = ggml_backend_sched_get_backend(scheduler, i);
        if (ggml_backend_is_cpu(backend)) {
            ggml_backend_cpu_set_use_ref(backend, true);
            found = true;
        }
    }
    if (!found)
        throw std::runtime_error("CPU backend not found for reference execution");
}
} // namespace haste
