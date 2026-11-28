#pragma once
#include <string>
namespace haste {
struct Config {
    std::string target = "models/Qwen3-8B-GGUF/Qwen3-8B-Q8_0.gguf";
    std::string draft = "models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf";
    std::string mode = "haste", device = "cpu", prompt = "The capital of France is", json;
    std::string draft_device = "metal";
    int threads = 8, context = 4096, tokens = 64, depth = 4, topk = 2, beam = 4, nodes = 16, fanout = 8;
    int draft_threads = 0; // zero inherits --threads
    std::string cpu_kernels = "reference";
    int cpu_poll = -1; // -1 uses llama.cpp disposable pools; 0..100 uses a persistent pool
    std::string chain_kv = "tree";
    std::string draft_softmax = "scalar";
    bool self_check = false;
};
int run(const Config &);
} // namespace haste
