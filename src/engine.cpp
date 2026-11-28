#include "haste/engine.hpp"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "haste/core.hpp"
#include "llama.h"
#include "nlohmann/json.hpp"
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <set>
#include <sys/resource.h>
#include <thread>
#ifdef __APPLE__
#include <CommonCrypto/CommonDigest.h>
#include <Accelerate/Accelerate.h>
#else
#include <openssl/sha.h>
#endif
#include <iomanip>
#include <sstream>
namespace haste {
void configure_reference_cpu(llama_context *ctx);
using Json = nlohmann::ordered_json;
using Clock = std::chrono::steady_clock;
static double now() {
    return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count();
}
struct Trace {
    double origin = now();
    std::mutex mutex;
    Json events = Json::array();
    void add(const char *name, double start, uint64_t round, int count = 0) {
        std::lock_guard<std::mutex> l(mutex);
        events.push_back({{"name", name},
                          {"start_ms", start - origin},
                          {"end_ms", now() - origin},
                          {"round", round},
                          {"count", count}});
    }
};
struct Row {
    Token token;
    int pos;
    std::vector<int> seqs;
    bool output = true;
};
class Runtime {
  public:
    llama_model *model = nullptr;
    llama_context *ctx = nullptr;
    const llama_vocab *vocab = nullptr;
    double top_ms = 0;
    bool vector_softmax = false;
    std::vector<double> exp_input, exp_output;
    ggml_threadpool_t pool = nullptr;
    int sequences;
    int batch_size = 512;
    Runtime(const std::string &path, const std::string &device, const Config &c, int nseq, int cells)
        : sequences(nseq) {
        vector_softmax = c.draft_softmax == "accelerate";
        auto mp = llama_model_default_params();
        ggml_backend_dev_t devices[2] = {nullptr, nullptr};
        if (device != "cpu") {
            for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                auto d = ggml_backend_dev_get(i);
                if (std::string(ggml_backend_reg_name(ggml_backend_dev_backend_reg(d))) == "MTL") {
                    devices[0] = d;
                    break;
                }
            }
            if (!devices[0])
                throw std::runtime_error(device + " device not available");
            mp.n_gpu_layers = -1;
        } else
            mp.n_gpu_layers = 0;
        mp.devices = devices;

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
        if (device == "cpu" && c.cpu_kernels == "reference")
            configure_reference_cpu(ctx);
        if (device == "cpu" && c.cpu_poll >= 0) {
            auto params = ggml_threadpool_params_default(c.threads);
            params.poll = c.cpu_poll;
            pool = ggml_threadpool_new(&params);
            if (!pool) {
                llama_free(ctx);
                llama_model_free(model);
                throw std::runtime_error("cannot create CPU threadpool");
            }
            llama_attach_threadpool(ctx, pool, pool);
        }
        vocab = llama_model_get_vocab(model);
    }
    ~Runtime() {
        if (ctx)
            llama_free(ctx);
        if (pool)
            ggml_threadpool_free(pool);
        if (model)
            llama_model_free(model);
    }
    Runtime(const Runtime &) = delete;
    Runtime &operator=(const Runtime &) = delete;
    llama_memory_t memory() {
        return llama_get_memory(ctx);
    }
    void clear() {
        llama_memory_clear(memory(), false);
    }
    void remove(int seq, int begin = -1) {
        if (!llama_memory_seq_rm(memory(), seq, begin, -1))
            throw std::runtime_error("KV rollback failed");
    }
    void copy(int from, int to) {
        llama_memory_seq_cp(memory(), from, to, -1, -1);
    }
    void keep(int seq) {
        llama_memory_seq_keep(memory(), seq);
    }
    void decode(const std::vector<Row> &rows) {
        if (rows.empty() || rows.size() > size_t(batch_size))
            throw std::runtime_error("invalid batch size");
        auto b = llama_batch_init(int(rows.size()), 0, sequences);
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
        llama_batch_free(b);
        if (rc)
            throw std::runtime_error("llama_decode failed: " + std::to_string(rc));
    }
    std::vector<Token> tokenize(const std::string &s) {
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
    std::string piece(Token t) {
        char b[256];
        int n = llama_token_to_piece(vocab, t, b, sizeof(b), 0, false);
        if (n >= 0)
            return std::string(b, n);
        std::string s(-n, '\0');
        llama_token_to_piece(vocab, t, s.data(), int(s.size()), 0, false);
        return s;
    }
    bool eog(Token t) {
        return llama_vocab_is_eog(vocab, t);
    }
    Token argmax(int row) {
        auto p = llama_get_logits_ith(ctx, row);
        return int(std::max_element(p, p + llama_vocab_n_tokens(vocab)) - p);
    }
    std::vector<float> logits(int row) {
        auto p = llama_get_logits_ith(ctx, row);
        return {p, p + llama_vocab_n_tokens(vocab)};
    }
    std::vector<Candidate> top(int row, int k) {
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
            for (int i = 0; i < n; ++i) exp_input[i] = double(p[i]) - max;
            vvexp(exp_output.data(), exp_input.data(), &n);
            // Keep the original sequential double-precision reduction order.
            for (int i = 0; i < n; ++i) total += exp_output[i];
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
    void prefill(const std::vector<Token> &t, int seq = 0) {
        for (size_t i = 0; i < t.size(); i += batch_size) {
            std::vector<Row> rows;
            for (size_t j = i; j < std::min(t.size(), i + batch_size); ++j)
                rows.push_back({t[j], int(j), {seq}, j + 1 == t.size()});
            decode(rows);
        }
    }
};
static void compatible(Runtime &a, Runtime &b) {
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
struct Ready {
    Tree tree;
    Hit hit = Hit::Miss;
    bool initial = false;
    uint64_t round = 0;
};
class Speculator {
    Runtime &r;
    const Config &c;
    Trace &trace;
    std::set<int> used{0};
    int limit;
    bool chain;
    uint64_t round = 0;
    int alloc() {
        for (int i = 1; i < limit; ++i)
            if (used.insert(i).second)
                return i;
        throw std::runtime_error("sequence budget exhausted");
    }
    void retain(const Tree &t) {
        std::set<int> live{t.root_seq};
        for (auto &n : t.nodes)
            live.insert(n.seq);
        auto old = used;
        for (int s : old)
            if (!live.count(s)) {
                r.remove(s);
                used.erase(s);
            }
    }
    int candidates() const {
        return std::max(8, 2 * c.topk);
    }
    Tree root(int from, int pos, Token token) {
        Tree t;
        t.root_seq = alloc();
        t.prefix_size = pos + 1;
        r.copy(from, t.root_seq);
        r.decode({{token, pos, {t.root_seq}}});
        t.next = r.top(0, candidates());
        return t;
    }
    struct Extension {
        int tree, parent;
        Candidate c;
        double score;
    };
    void expand(std::vector<Tree> &trees) {
        auto start = now();
        std::vector<Extension> selected;
        for (size_t ti = 0; ti < trees.size(); ++ti) {
            auto &t = trees[ti];
            if (t.complete)
                continue;
            int depth = t.nodes.empty() ? 0 : t.nodes.back().depth;
            if (depth >= c.depth || int(t.nodes.size()) >= c.nodes) {
                t.complete = true;
                continue;
            }
            std::vector<Extension> options;
            for (int p = -1; p < int(t.nodes.size()); ++p) {
                if (t.depth(p) != depth)
                    continue;
                const auto &next = p < 0 ? t.next : t.nodes[p].next;
                int count = 0;
                if (p >= 0 && r.eog(t.nodes[p].token))
                    continue;
                for (auto x : next) {
                    options.push_back({int(ti), p, x, (p < 0 ? 1 : t.nodes[p].score) * x.probability});
                    if (++count >= (chain ? 1 : c.topk))
                        break;
                }
            }
            std::stable_sort(options.begin(), options.end(),
                             [](auto &a, auto &b) { return a.score > b.score; });
            int take = std::min({int(options.size()), chain ? 1 : c.beam, c.nodes - int(t.nodes.size())});
            selected.insert(selected.end(), options.begin(), options.begin() + take);
            if (!take)
                t.complete = true;
        }
        trace.add("draft_schedule", start, round, int(selected.size()));
        if (selected.empty())
            return;
        std::vector<Row> rows;
        std::vector<std::pair<int, int>> ids;
        for (auto &e : selected) {
            auto &t = trees[e.tree];
            int seq = alloc();
            r.copy(t.seq(e.parent), seq);
            int d = t.depth(e.parent) + 1;
            rows.push_back({e.c.token, t.prefix_size + d - 1, {seq}});
            ids.push_back({e.tree, int(t.nodes.size())});
            t.nodes.push_back({e.c.token, e.parent, d, seq, e.score, {}});
        }
        start = now();
        r.decode(rows);
        trace.add("draft_batch", start, round, int(rows.size()));
        for (size_t i = 0; i < ids.size(); ++i) {
            auto &t = trees[ids[i].first];
            t.nodes[ids[i].second].next = r.top(int(i), candidates());
            if (t.nodes.back().depth >= c.depth || int(t.nodes.size()) >= c.nodes)
                t.complete = true;
        }
    }
    void finish(std::vector<Tree> &trees) {
        while (std::any_of(trees.begin(), trees.end(), [](auto &t) { return !t.complete; }))
            expand(trees);
    }

  public:
    Mailbox<Ready> ready;
    Mailbox<Verification> outcomes;
    Speculator(Runtime &runtime, const Config &config, Trace &t)
        : r(runtime), c(config), trace(t), limit(runtime.sequences),
          chain(c.mode == "ssd" || c.mode == "sd-chain") {}
    void execute(std::vector<Token> prompt, Token seed) {
        try {
            double start = now();
            r.prefill(prompt);
            Tree current = root(0, int(prompt.size()), seed);
            std::vector<Tree> init{std::move(current)};
            finish(init);
            current = std::move(init[0]);
            retain(current);
            trace.add("draft_initial", start, 0);
            ready.put({current, Hit::Miss, true, 0});
            for (;;) {
                bool async = c.mode == "ssd" || c.mode == "haste";
                std::vector<Prediction> predictions;
                std::vector<Tree> forest;
                std::optional<Verification> actual;
                if (async) {
                    start = now();
                    predictions = predict(current, round, c.fanout, c.topk);
                    trace.add("outcome_prediction", start, round, int(predictions.size()));
                    // Prepare roots together before extending the outcome trees.
                    actual = outcomes.take(false);
                    if (!actual && !predictions.empty()) {
                        std::vector<Row> rows;
                        for (auto &p : predictions) {
                            Tree t;
                            t.root_seq = alloc();
                            t.prefix_size = current.prefix_size + current.depth(p.key.node) + 1;
                            r.copy(current.seq(p.key.node), t.root_seq);
                            rows.push_back({p.key.bonus, t.prefix_size - 1, {t.root_seq}});
                            forest.push_back(std::move(t));
                        }
                        start = now();
                        r.decode(rows);
                        trace.add("draft_batch", start, round, int(rows.size()));
                        for (size_t i = 0; i < forest.size(); ++i)
                            forest[i].next = r.top(int(i), candidates());
                    }
                    while (!actual && !forest.empty() &&
                           std::any_of(forest.begin(), forest.end(), [](auto &t) { return !t.complete; })) {
                        actual = outcomes.take(false);
                        if (actual)
                            break;
                        expand(forest);
                    }
                }
                if (!actual)
                    actual = outcomes.take();
                if (!actual || actual->stop)
                    break;
                if (actual->key.round != round)
                    throw std::runtime_error("stale verification outcome");
                int matched = -1;
                for (size_t i = 0; i < forest.size(); ++i)
                    if (predictions[i].key == actual->key)
                        matched = int(i);
                Hit hit = classify(matched < 0 ? nullptr : &forest[matched]);
                start = now();
                if (hit != Hit::Miss) {
                    current = std::move(forest[matched]);
                    retain(current);
                } else {
                    int from = current.seq(actual->key.node),
                        pos = current.prefix_size + current.depth(actual->key.node);
                    // Preserve only the accepted path before constructing fallback.
                    auto old = used;
                    for (int s : old)
                        if (s != from) {
                            r.remove(s);
                            used.erase(s);
                        }
                    current = root(from, pos, actual->key.bonus);
                    retain(current);
                }
                trace.add("draft_recovery", start, round);
                if (hit == Hit::Miss) {
                    start = now();
                    std::vector<Tree> fallback{std::move(current)};
                    finish(fallback);
                    current = std::move(fallback[0]);
                    trace.add("fallback_build", start, round);
                }
                current.validate();
                ++round;
                ready.put({current, hit, false, round});
            }
            ready.close();
        } catch (...) {
            ready.close(std::current_exception());
            outcomes.close(std::current_exception());
        }
    }
};
static std::vector<Row> tree_rows(Runtime &r, const Tree &t, Token seed, int pos, bool linear = false) {
    if (linear) {
        std::vector<Row> rows{{seed, pos, {0}}};
        for (size_t i = 0; i < t.nodes.size(); ++i) {
            if (t.nodes[i].parent != int(i) - 1 || t.nodes[i].depth != int(i) + 1)
                throw std::runtime_error("linear verifier received a branching tree");
            rows.push_back({t.nodes[i].token, pos + int(i) + 1, {0}});
        }
        return rows;
    }
    std::vector<int> all{0};
    for (size_t i = 0; i < t.nodes.size(); ++i) {
        all.push_back(int(i) + 1);
        r.copy(0, int(i) + 1);
    }
    std::vector<Row> rows{{seed, pos, all}};
    for (size_t i = 0; i < t.nodes.size(); ++i) {
        std::vector<int> descendants{int(i) + 1};
        for (size_t j = i + 1; j < t.nodes.size(); ++j) {
            auto p = t.path(int(j));
            if (std::find(p.begin(), p.end(), int(i)) != p.end())
                descendants.push_back(int(j) + 1);
        }
        rows.push_back({t.nodes[i].token, pos + t.nodes[i].depth, descendants});
    }
    return rows;
}
static void rollback(Runtime &r, const Verification &v, int pos, bool linear = false) {
    int seq = linear ? 0 : v.key.node + 1;
    if (seq) {
        r.remove(0);
        r.copy(seq, 0);
    }
    r.remove(0, pos + v.accepted + 1);
    r.keep(0);
}
static Json identity(const std::string &path) {
    Json j = {{"path", std::filesystem::absolute(path).string()},
              {"bytes", std::filesystem::file_size(path)}};
    // Hash on every run, not just trust a stale download sidecar.
#ifdef __APPLE__
    CC_SHA256_CTX state;
    CC_SHA256_Init(&state);
#else
    SHA256_CTX state;
    SHA256_Init(&state);
#endif
    std::ifstream input(path, std::ios::binary);
    std::vector<char> bytes(8 * 1024 * 1024);
    while (input) {
        input.read(bytes.data(), bytes.size());
        if (input.gcount()) {
#ifdef __APPLE__
            CC_SHA256_Update(&state, bytes.data(), CC_LONG(input.gcount()));
#else
            SHA256_Update(&state, bytes.data(), input.gcount());
#endif
        }
    }
    if (!input.eof())
        throw std::runtime_error("model hash read failed");
    unsigned char digest[32];
#ifdef __APPLE__
    CC_SHA256_Final(digest, &state);
#else
    SHA256_Final(digest, &state);
#endif
    std::ostringstream hex;
    for (auto x : digest)
        hex << std::hex << std::setw(2) << std::setfill('0') << int(x);
    j["sha256"] = hex.str();
    std::ifstream side(path + ".source.json");
    if (side) {
        Json s;
        side >> s;
        if (s.value("sha256", "") != j["sha256"])
            throw std::runtime_error("model checksum differs from source metadata");
        j["source"] = s;
    }
    return j;
}
static double overlap(const Json &events) {
    std::vector<std::pair<double, double>> target, draft;
    for (auto &e : events) {
        auto n = e["name"].get<std::string>();
        if (n == "target_verify")
            target.push_back({e["start_ms"], e["end_ms"]});
        if (n == "draft_batch")
            draft.push_back({e["start_ms"], e["end_ms"]});
    }
    double sum = 0;
    for (auto a : target)
        for (auto b : draft)
            sum += std::max(0.0, std::min(a.second, b.second) - std::max(a.first, b.first));
    return sum;
}
int run(const Config &c) {
    const std::set<std::string> modes{"ar", "sd-chain", "sd-tree", "ssd", "haste"};
    if (!modes.count(c.mode) || (c.device != "cpu" && c.device != "metal") || (c.draft_device != "cpu" && c.draft_device != "metal"))
        throw std::runtime_error("invalid mode or device");
    if (c.tokens < 1 || c.tokens > c.context || c.context < 32 || c.context > 131072 || c.threads < 1 ||
        c.depth < 1 || c.depth > 32 || c.nodes < 1 || c.nodes > 128 || c.topk < 1 || c.topk > 16 ||
        c.beam < 1 || c.beam > 32 || c.fanout < 1 || c.fanout > 32)
        throw std::runtime_error("invalid budget");
    if ((c.chain_kv != "linear" && c.chain_kv != "tree") || c.cpu_poll < -1 || c.cpu_poll > 100 || c.draft_threads < 0 || (c.cpu_kernels != "reference" && c.cpu_kernels != "optimized"))
        throw std::runtime_error("invalid CPU polling, draft threads or CPU kernels");
    if (c.draft_softmax != "scalar" && c.draft_softmax != "accelerate")
        throw std::runtime_error("invalid draft softmax");
#ifndef __APPLE__
    if (c.draft_softmax == "accelerate")
        throw std::runtime_error("Accelerate softmax requires Apple platforms");
#endif
    int seqs = 2 + (c.fanout + 2) * (c.nodes + 1);
    if (seqs > 256 || c.fanout * c.beam > 512)
        throw std::runtime_error("forest exceeds sequence/batch limit");
    Json report = {{"mode", c.mode},
                   {"target_device", c.device}, {"draft_device", c.draft_device},
                   {"llama_revision", HASTE_LLAMA_REV},
                   {"target", identity(c.target)}};
    bool ar = c.mode == "ar";
    if (!ar)
        report["draft"] = identity(c.draft);
    report["config"] = {
        {"threads", c.threads},    {"context", c.context},
        {"tokens", c.tokens},      {"depth", c.depth},
        {"top_k", c.topk},         {"beam", c.beam},
        {"nodes", c.nodes},        {"fanout", c.fanout},
        {"sampling", "greedy"},    {"kv_type", "f16"},
        {"draft_softmax", c.draft_softmax}, {"chain_kv", c.chain_kv}, {"cpu_poll", c.cpu_poll}, {"flash_attention", true}, {"draft_threads", c.draft_threads ? c.draft_threads : c.threads},
        {"draft_cpu_kernels", c.draft_device == "cpu" ? c.cpu_kernels : "default"},
        {"cpu_kernels", c.device == "cpu" ? c.cpu_kernels : "default"}};
    llama_backend_init();
    Runtime target(c.target, c.device, c, c.nodes + 2, c.context + c.nodes + 512);
    std::unique_ptr<Runtime> draft;
    if (!ar) {
        auto draft_config = c;
        if (c.draft_threads) draft_config.threads = c.draft_threads;
        draft = std::make_unique<Runtime>(c.draft, c.draft_device, draft_config, seqs, c.context + seqs + 512);
        compatible(target, *draft);
    }
    auto prompt = target.tokenize(c.prompt);
    if (int(prompt.size()) + c.tokens + c.depth + 1 > c.context)
        throw std::runtime_error("prompt and output exceed context budget");
    if (draft && draft->tokenize(c.prompt) != prompt)
        throw std::runtime_error("prompt tokenization mismatch");
    // Warm the kernels without retaining generated state.
    target.decode({{prompt[0], 0, {0}}});
    target.clear();
    if (draft) {
        draft->decode({{prompt[0], 0, {0}}});
        draft->clear();
    }
    Trace trace;
    double begin = now(), pstart = now();
    target.prefill(prompt);
    double prefill = now() - pstart;
    Token seed = target.argmax(-1);
    std::vector<Token> output{seed};
    double first = now() - begin, decode_start = now();
    if (!target.eog(seed))
        std::cout << target.piece(seed) << std::flush;
    report["rounds"] = Json::array();
    int pos = int(prompt.size());
    uint64_t round = 0;
    std::unique_ptr<Speculator> spec;
    std::thread worker;
    auto stop_worker = [&] {
        if (spec) {
            spec->outcomes.close();
            spec->ready.close();
        }
        if (worker.joinable())
            worker.join();
    };
    try {
        if (!ar && c.tokens > 1 && !target.eog(seed)) {
            spec = std::make_unique<Speculator>(*draft, c, trace);
            worker = std::thread([&] { spec->execute(prompt, seed); });
        }
        while (int(output.size()) < c.tokens && !target.eog(output.back())) {
            double wait = now();
            Tree t;
            Hit hit = Hit::Miss;
            if (spec) {
                auto ready = spec->ready.take();
                if (!ready)
                    throw std::runtime_error("draft stopped unexpectedly");
                if (ready->round != round)
                    throw std::runtime_error("stale draft");
                t = std::move(ready->tree);
                hit = ready->hit;
            }
            double waiting = now() - wait;
            trace.add("target_wait", wait, round);
            t.validate();
            if (c.self_check && round == 0 && !ar)
                target.copy(0, c.nodes + 1);
            const bool linear = c.chain_kv == "linear" && (c.mode == "ssd" || c.mode == "sd-chain");
            auto rows = tree_rows(target, t, seed, pos, linear);
            double start = now();
            target.decode(rows);
            trace.add("target_verify", start, round, int(rows.size()));
            double verify_ms = now() - start;
            std::vector<Token> choices;
            Json confidence = Json::array();
            for (size_t i = 0; i < rows.size(); ++i) {
                choices.push_back(target.argmax(int(i)));
                auto logits = llama_get_logits_ith(target.ctx, int(i));
                int best = choices.back(), second = best == 0 ? 1 : 0;
                for (int j = 0; j < llama_vocab_n_tokens(target.vocab); ++j)
                    if (j != best && logits[j] > logits[second])
                        second = j;
                confidence.push_back({{"token", best},
                                      {"logit", logits[best]},
                                      {"runner_up", second},
                                      {"runner_up_logit", logits[second]},
                                      {"margin", logits[best] - logits[second]}});
            }
            if (c.self_check && round == 0 && !ar) {
                std::vector<std::vector<float>> expected;
                for (size_t i = 0; i < rows.size(); ++i)
                    expected.push_back(target.logits(int(i)));
                double worst = 0;
                size_t violations = 0;
                for (int n = -1; n < int(t.nodes.size()); ++n) {
                    auto path = prompt;
                    path.push_back(seed);
                    for (int id : t.path(n))
                        path.push_back(t.nodes[id].token);
                    target.keep(c.nodes + 1);
                    target.copy(c.nodes + 1, 0);
                    std::vector<Row> independent;
                    for (size_t k = prompt.size(); k < path.size(); ++k)
                        independent.push_back({path[k], int(k), {0}});
                    int check_row = int(independent.size()) - 1;

                    target.decode(independent);
                    auto got = target.logits(check_row);
                    for (size_t j = 0; j < got.size(); ++j) {
                        double d = std::abs(double(got[j]) - expected[n + 1][j]);
                        worst = std::max(worst, d);
                        if (d > 0.005 + 0.005 * std::abs(expected[n + 1][j]))
                            ++violations;
                    }
                    if (target.argmax(check_row) != choices[n + 1])
                        throw std::runtime_error("tree/path argmax mismatch node=" + std::to_string(n) +
                                                 " expected=" + std::to_string(choices[n + 1]) +
                                                 " actual=" + std::to_string(target.argmax(check_row)) +
                                                 " max_abs=" + std::to_string(worst));
                }
                if (violations)
                    throw std::runtime_error("tree/path logits exceed tolerance");
                report["tree_check_max_abs_error"] = worst;
                target.keep(c.nodes + 1);
                target.copy(c.nodes + 1, 0);
                target.keep(0);
                target.decode(tree_rows(target, t, seed, pos, linear));
            }
            auto v = walk(t, choices, round, c.tokens - int(output.size()),
                          [&](Token x) { return target.eog(x); });
            for (Token x : v.tokens) {
                output.push_back(x);
                if (!target.eog(x))
                    std::cout << target.piece(x) << std::flush;
            }
            double recovery = now();
            if (!v.stop)
                rollback(target, v, pos, linear);
            trace.add("target_recovery", recovery, round);
            report["rounds"].push_back({{"round", round},
                                        {"tree_nodes", t.nodes.size()},
                                        {"accepted", v.accepted},
                                        {"committed", v.tokens.size()},
                                        {"hit", hit == Hit::Full      ? "full"
                                                : hit == Hit::Partial ? "partial"
                                                                      : "miss"},
                                        {"wait_ms", waiting},
                                        {"verify_ms", verify_ms},
                                        {"kv_position_before", pos},
                                        {"outcome_node", v.key.node},
                                        {"bonus", v.key.bonus},
                                        {"target_choices", choices},
                                        {"target_confidence", confidence}});
            if (spec)
                spec->outcomes.put(v);
            if (v.stop)
                break;
            pos += int(v.tokens.size());
            seed = v.key.bonus;
            ++round;
        }
        stop_worker();
    } catch (...) {
        stop_worker();
        throw;
    }
    double elapsed = now() - decode_start;
    report["prompt_tokens"] = prompt;
    report["output_tokens"] = output;
    report["prefill_ms"] = prefill;
    report["ttft_ms"] = first;
    report["decode_ms"] = elapsed;
    report["decode_tokens"] = output.size() - 1;
    report["decode_tokens_per_second"] = elapsed > 0 ? (output.size() - 1) * 1000.0 / elapsed : 0;
    report["generation_ms"] = now() - begin;
    report["events"] = trace.events;
    report["overlap_ms"] = overlap(trace.events);
    struct rusage usage {};
    getrusage(RUSAGE_SELF, &usage);
    report["peak_rss_bytes"] = usage.ru_maxrss;
#ifndef __APPLE__
    report["peak_rss_bytes"] = uint64_t(usage.ru_maxrss) * 1024;
#endif
    report["model_tensor_bytes"] = {{"target", llama_model_size(target.model)},
                                    {"draft", draft ? llama_model_size(draft->model) : 0}};
    int full = 0, partial = 0, miss = 0, accepted = 0;
    for (auto &r : report["rounds"]) {
        accepted += r["accepted"].get<int>();
        if (r["round"].get<int>() == 0)
            continue;
        std::string h = r["hit"];
        if (h == "full")
            ++full;
        else if (h == "partial")
            ++partial;
        else
            ++miss;
    }
    bool async = c.mode == "ssd" || c.mode == "haste";
    int trials = full + partial + miss;
    report["cache"] = {{"applicable", async},
                       {"full_hits", async ? full : 0},
                       {"partial_hits", async ? partial : 0},
                       {"misses", async ? miss : 0},
                       {"hit_rate", async && trials ? double(full + partial) / trials : 0}};
    report["accepted_tokens"] = accepted;
    Json sums = Json::object();
    for (auto &e : trace.events) {
        std::string name = e["name"];
        sums[name] = sums.value(name, 0.0) + e["end_ms"].get<double>() - e["start_ms"].get<double>();
    }
    report["event_totals_ms"] = sums;
    report["draft_top_ms"] = draft ? draft->top_ms : 0;
    report["timing_note"] = "Decode excludes the first target token and includes initial drafting and final "
                            "worker drain. Self-check timings are diagnostic only. Host forward intervals "
                            "include backend synchronization; overlap is not a GPU hardware counter.";
    if (!c.json.empty()) {
        std::ofstream f(c.json);
        if (!f)
            throw std::runtime_error("cannot write metrics");
        f << report.dump(2) << '\n';
    }
    std::cout << '\n';
    std::cerr << "haste: " << output.size() << " tokens, " << report["decode_tokens_per_second"]
              << " tok/s, overlap " << report["overlap_ms"] << " ms\n";
    return 0;
}
} // namespace haste
