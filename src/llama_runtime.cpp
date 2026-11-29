#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "haste/runtime.hpp"
#include "llama.h"
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <numeric>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#endif
namespace haste {
void configure_reference_cpu(llama_context *ctx);
static double now() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
static ggml_backend_dev_t select_device(const std::string &name) {
    if (name == "cpu")
        return nullptr;
    const auto requested = parse_device(name);
    int index = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto d = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(d);
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU)
            continue;
        if (requested.registry == ggml_backend_reg_name(ggml_backend_dev_backend_reg(d)) &&
            index++ == requested.index)
            return d;
    }
    throw std::runtime_error("device " + name +
                             " unavailable; use --list-devices and build the requested GGML backend");
}
void initialize_backends(const Config &c) {
    const bool vulkan = parse_device(c.device).registry == "Vulkan" ||
                        (c.mode != "ar" && parse_device(c.draft_device).registry == "Vulkan");
    // llama.cpp exposes these process-wide switches only through the environment.
    // Set them before registration/device initialization, never from worker threads.
    if (vulkan && c.vulkan_kernels == "accurate") {
        if (setenv("GGML_VK_DISABLE_F16", "1", 1) || setenv("GGML_VK_DISABLE_COOPMAT", "1", 1))
            throw std::runtime_error("cannot configure Vulkan accurate kernels");
    }
    llama_backend_init();
}
void list_devices() {
    llama_backend_init();
    std::map<std::string, int> indices;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto d = ggml_backend_dev_get(i);
        const std::string registry = ggml_backend_reg_name(ggml_backend_dev_backend_reg(d));
        std::string selector;
        if (registry == "CPU")
            selector = "cpu";
        else if (registry == "MTL")
            selector = "metal";
        else if (registry == "Vulkan")
            selector = "vulkan";
        else
            continue;
        const auto type = ggml_backend_dev_type(d);
        if (selector != "cpu") {
            if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU)
                continue;
            selector += ":" + std::to_string(indices[registry]++);
        }
        std::cout << selector << " [" << registry << " / " << ggml_backend_dev_name(d)
                  << "]: " << ggml_backend_dev_description(d) << '\n';
    }
}
class LlamaRuntime final : public Runtime {
  public:
    llama_model *model = nullptr;
    llama_context *ctx = nullptr;
    const llama_vocab *vocab = nullptr;
    bool vector_softmax = false;
    std::vector<double> exp_input, exp_output;
    ggml_threadpool_t pool = nullptr;
    int batch_size = 512;
    llama_batch batch{};
    LlamaRuntime(const std::string &path, const std::string &device, const Config &c, int nseq, int cells)
        : Runtime(nseq) {
        vector_softmax = c.draft_softmax == "accelerate";
        auto mp = llama_model_default_params();
        auto selected = select_device(device);
        ggml_backend_dev_t devices[2] = {selected, nullptr};
        mp.devices = devices;
        mp.n_gpu_layers = selected ? -1 : 0;
        mp.split_mode = LLAMA_SPLIT_MODE_NONE;
        backend = selected ? ggml_backend_reg_name(ggml_backend_dev_backend_reg(selected)) : "CPU";
        device_name = selected ? ggml_backend_dev_name(selected) : "CPU";
        description = selected ? ggml_backend_dev_description(selected) : "Host CPU";

        model = llama_model_load_from_file(path.c_str(), mp);
        if (!model)
            throw std::runtime_error("cannot load " + path);
        auto cp = llama_context_default_params();
        cp.n_ctx = cells;
        cp.n_batch = batch_size;
        cp.n_ubatch = batch_size;
        cp.n_seq_max = nseq;
        cp.kv_unified = true;
        cp.n_threads = c.threads;
        cp.n_threads_batch = c.threads;
        cp.offload_kqv = device != "cpu";
        cp.op_offload = device != "cpu";
        cp.type_k = GGML_TYPE_F16;
        cp.type_v = GGML_TYPE_F16;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        ctx = llama_init_from_model(model, cp);
        if (!ctx) {
            llama_model_free(model);
            model = nullptr;
            throw std::runtime_error("cannot create context");
        }
        try {
            if (device == "cpu" && c.cpu_kernels == "reference")
                configure_reference_cpu(ctx);
            if (device == "cpu" && c.cpu_poll >= 0) {
                auto params = ggml_threadpool_params_default(c.threads);
                params.poll = c.cpu_poll;
                pool = ggml_threadpool_new(&params);
                if (!pool) {
                    throw std::runtime_error("cannot create CPU threadpool");
                }
                llama_attach_threadpool(ctx, pool, pool);
            }
            vocab = llama_model_get_vocab(model);
            batch = llama_batch_init(batch_size, 0, sequences);
        } catch (...) {
            llama_free(ctx);
            if (pool)
                ggml_threadpool_free(pool);
            llama_model_free(model);
            throw;
        }
    }
    ~LlamaRuntime() {
        llama_batch_free(batch);
        if (ctx)
            llama_free(ctx);
        if (pool)
            ggml_threadpool_free(pool);
        if (model)
            llama_model_free(model);
    }
    void check_compatible(Runtime &other) override;
    uint64_t tensor_bytes() const override {
        return llama_model_size(model);
    }
    llama_memory_t memory() {
        return llama_get_memory(ctx);
    }
    void clear() override {
        llama_memory_clear(memory(), false);
    }
    void remove(int seq, int begin = -1) override {
        if (!llama_memory_seq_rm(memory(), seq, begin, -1))
            throw std::runtime_error("KV rollback failed");
    }
    void copy(int from, int to) override {
        llama_memory_seq_cp(memory(), from, to, -1, -1);
    }
    void keep(int seq) override {
        llama_memory_seq_keep(memory(), seq);
    }
    void decode(const std::vector<Row> &rows) override {
        if (rows.empty() || rows.size() > size_t(batch_size))
            throw std::runtime_error("invalid batch size");
        auto &b = batch;
        b.n_tokens = int(rows.size());
        for (size_t i = 0; i < rows.size(); ++i) {
            b.token[i] = rows[i].token;
            b.pos[i] = rows[i].pos;
            b.n_seq_id[i] = int(rows[i].seqs.size());
            b.logits[i] = rows[i].output;
            std::copy(rows[i].seqs.begin(), rows[i].seqs.end(), b.seq_id[i]);
        }
        int rc = llama_decode(ctx, b);
        llama_synchronize(ctx);
        if (rc)
            throw std::runtime_error("llama_decode failed: " + std::to_string(rc));
    }
    std::vector<Token> tokenize(const std::string &s) override {
        int n = llama_tokenize(vocab, s.data(), int(s.size()), nullptr, 0, true, true);
        if (n == 0)
            throw std::runtime_error("empty prompt");
        std::vector<Token> t(size_t(std::abs(n)));
        n = llama_tokenize(vocab, s.data(), int(s.size()), t.data(), int(t.size()), true, true);
        if (n < 0)
            throw std::runtime_error("tokenization failed");
        t.resize(n);
        return t;
    }
    std::string piece(Token t) override {
        char b[256];
        int n = llama_token_to_piece(vocab, t, b, sizeof(b), 0, false);
        if (n >= 0)
            return std::string(b, n);
        std::string s(-n, '\0');
        llama_token_to_piece(vocab, t, s.data(), int(s.size()), 0, false);
        return s;
    }
    bool eog(Token t) override {
        return llama_vocab_is_eog(vocab, t);
    }
    Token argmax(int row) override {
        auto p = llama_get_logits_ith(ctx, row);
        return int(std::max_element(p, p + llama_vocab_n_tokens(vocab)) - p);
    }
    std::vector<float> logits(int row) override {
        auto p = llama_get_logits_ith(ctx, row);
        return {p, p + llama_vocab_n_tokens(vocab)};
    }
    std::vector<Candidate> top(int row, int k) override {
        const double started = now();
        auto p = llama_get_logits_ith(ctx, row);
        int n = llama_vocab_n_tokens(vocab);
        k = std::min(k, n);
        // Keep only k indices, with the worst retained candidate at the heap root.
        // Preserve the original ordering, including lower token IDs on ties.
        auto better = [&](int a, int b) { return p[a] == p[b] ? a < b : p[a] > p[b]; };
        std::vector<int> ids(k);
        std::iota(ids.begin(), ids.end(), 0);
        std::make_heap(ids.begin(), ids.end(), better);
        for (int i = k; i < n; ++i) {
            if (better(i, ids.front())) {
                std::pop_heap(ids.begin(), ids.end(), better);
                ids.back() = i;
                std::push_heap(ids.begin(), ids.end(), better);
            }
        }
        std::sort_heap(ids.begin(), ids.end(), better);
        double total = 0, max = p[ids[0]];
#ifdef __APPLE__
        if (vector_softmax) {
            exp_input.resize(n);
            exp_output.resize(n);
            for (int i = 0; i < n; ++i)
                exp_input[i] = double(p[i]) - max;
            vvexp(exp_output.data(), exp_input.data(), &n);
            // Keep the original sequential double-precision reduction order.
            for (int i = 0; i < n; ++i)
                total += exp_output[i];
        } else
#endif
        {
            for (int i = 0; i < n; ++i)
                total += std::exp(double(p[i]) - max);
        }
        std::vector<Candidate> out;
        for (int i = 0; i < k; ++i)
            out.push_back({ids[i], std::exp(double(p[ids[i]]) - max) / total});
        top_ms += now() - started;
        return out;
    }
    void prefill(const std::vector<Token> &t, int seq = 0) override {
        for (size_t i = 0; i < t.size(); i += batch_size) {
            std::vector<Row> rows;
            for (size_t j = i; j < std::min(t.size(), i + batch_size); ++j)
                rows.push_back({t[j], int(j), {seq}, j + 1 == t.size()});
            decode(rows);
        }
    }
};
void LlamaRuntime::check_compatible(Runtime &other) {
    auto &a = *this;
    auto &b = dynamic_cast<LlamaRuntime &>(other);
    if (llama_vocab_n_tokens(a.vocab) != llama_vocab_n_tokens(b.vocab) ||
        llama_vocab_type(a.vocab) != llama_vocab_type(b.vocab) ||
        llama_vocab_bos(a.vocab) != llama_vocab_bos(b.vocab) ||
        llama_vocab_eos(a.vocab) != llama_vocab_eos(b.vocab) ||
        llama_vocab_get_add_bos(a.vocab) != llama_vocab_get_add_bos(b.vocab) ||
        llama_vocab_get_add_eos(a.vocab) != llama_vocab_get_add_eos(b.vocab))
        throw std::runtime_error("incompatible tokenizer configuration");
    for (int i = 0; i < llama_vocab_n_tokens(a.vocab); ++i)
        if (std::strcmp(llama_vocab_get_text(a.vocab, i), llama_vocab_get_text(b.vocab, i)) ||
            llama_vocab_get_attr(a.vocab, i) != llama_vocab_get_attr(b.vocab, i) || a.eog(i) != b.eog(i))
            throw std::runtime_error("incompatible vocabulary token " + std::to_string(i));
    for (auto key : {"tokenizer.ggml.model", "tokenizer.ggml.pre"}) {
        char x[512] = {}, y[512] = {};
        llama_model_meta_val_str(a.model, key, x, sizeof(x));
        llama_model_meta_val_str(b.model, key, y, sizeof(y));
        if (std::strcmp(x, y))
            throw std::runtime_error("incompatible tokenizer metadata");
    }
}
std::unique_ptr<Runtime> make_runtime(const std::string &path, const std::string &device, const Config &c,
                                      int sequences, int cells) {
    return std::make_unique<LlamaRuntime>(path, device, c, sequences, cells);
}
} // namespace haste
