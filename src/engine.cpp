#include "haste/engine.hpp"
#include "haste/core.hpp"
#include "haste/runtime.hpp"
#include "nlohmann/json.hpp"
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <sys/resource.h>
#include <thread>
#ifdef __APPLE__
#include <CommonCrypto/CommonDigest.h>
#else
#include <openssl/sha.h>
#endif
#include <iomanip>
#include <sstream>
namespace haste {
using Json = nlohmann::ordered_json;
using Clock = std::chrono::steady_clock;
static double now() {
    return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count();
}
struct Trace {
    struct Event {
        const char *name;
        double start, end;
        uint64_t round;
        int count;
    };
    double origin = now();
    // One writer per buffer. Read only after the draft worker has joined.
    std::vector<Event> target_events, draft_events;
    explicit Trace(int tokens) {
        target_events.reserve(size_t(tokens) * 4);
        draft_events.reserve(size_t(tokens) * 32);
    }
    void add(const char *name, double start, uint64_t round, int count = 0) {
        const double end = now();
        auto &events = std::this_thread::get_id() == owner ? target_events : draft_events;
        events.push_back({name, start - origin, end - origin, round, count});
    }
    Json serialize() const {
        auto events = target_events;
        events.insert(events.end(), draft_events.begin(), draft_events.end());
        std::stable_sort(events.begin(), events.end(),
                         [](const Event &a, const Event &b) { return a.end < b.end; });
        Json result = Json::array();
        for (const auto &e : events)
            result.push_back({{"name", e.name},
                              {"start_ms", e.start},
                              {"end_ms", e.end},
                              {"round", e.round},
                              {"count", e.count}});
        return result;
    }

  private:
    const std::thread::id owner = std::this_thread::get_id();
};
struct RoundRecord {
    uint64_t round;
    size_t nodes, committed;
    int accepted, pos, outcome_node;
    Token bonus;
    Hit hit;
    double waiting, verify_ms;
    std::vector<Token> choices;
    Json confidence;
};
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
    parse_device(c.device);
    parse_device(c.draft_device);
    if (!modes.count(c.mode))
        throw std::runtime_error("invalid mode or device");
    if (c.tokens < 1 || c.tokens > c.context || c.context < 32 || c.context > 131072 || c.threads < 1 ||
        c.depth < 1 || c.depth > 32 || c.nodes < 1 || c.nodes > 128 || c.topk < 1 || c.topk > 16 ||
        c.beam < 1 || c.beam > 32 || c.fanout < 1 || c.fanout > 32)
        throw std::runtime_error("invalid budget");
    if ((c.chain_kv != "linear" && c.chain_kv != "tree") || c.cpu_poll < -1 || c.cpu_poll > 100 ||
        c.draft_threads < 0 || (c.cpu_kernels != "reference" && c.cpu_kernels != "optimized"))
        throw std::runtime_error("invalid CPU polling, draft threads or CPU kernels");
    if (c.vulkan_kernels != "accurate" && c.vulkan_kernels != "optimized")
        throw std::runtime_error("invalid Vulkan kernels: use accurate or optimized");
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
                   {"target_device", c.device},
                   {"draft_device", c.draft_device},
                   {"llama_revision", HASTE_LLAMA_REV},
                   {"target", identity(c.target)}};
    bool ar = c.mode == "ar";
    if (!ar)
        report["draft"] = identity(c.draft);
    report["config"] = {{"threads", c.threads},
                        {"context", c.context},
                        {"tokens", c.tokens},
                        {"depth", c.depth},
                        {"top_k", c.topk},
                        {"beam", c.beam},
                        {"nodes", c.nodes},
                        {"fanout", c.fanout},
                        {"vulkan_kernels", c.vulkan_kernels},
                        {"diagnostics", c.diagnostics},
                        {"stream_output", c.stream_output},
                        {"sampling", "greedy"},
                        {"kv_type", "f16"},
                        {"draft_softmax", c.draft_softmax},
                        {"chain_kv", c.chain_kv},
                        {"cpu_poll", c.cpu_poll},
                        {"flash_attention", true},
                        {"draft_threads", c.draft_threads ? c.draft_threads : c.threads},
                        {"draft_cpu_kernels", c.draft_device == "cpu" ? c.cpu_kernels : "default"},
                        {"cpu_kernels", c.device == "cpu" ? c.cpu_kernels : "default"}};
    initialize_backends(c);
    auto target_owner = make_runtime(c.target, c.device, c, c.nodes + 2, c.context + c.nodes + 512);
    Runtime &target = *target_owner;
    std::unique_ptr<Runtime> draft;
    if (!ar) {
        auto draft_config = c;
        if (c.draft_threads)
            draft_config.threads = c.draft_threads;
        draft = make_runtime(c.draft, c.draft_device, draft_config, seqs, c.context + seqs + 512);
        target.check_compatible(*draft);
    }
    report["target_backend"] = {
        {"registry", target.backend}, {"device", target.device_name}, {"description", target.description}};
    if (draft)
        report["draft_backend"] = {{"registry", draft->backend},
                                   {"device", draft->device_name},
                                   {"description", draft->description}};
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
    Trace trace(c.tokens);
    std::vector<RoundRecord> round_records;
    round_records.reserve(c.tokens);
    double begin = now(), pstart = now();
    target.prefill(prompt);
    double prefill = now() - pstart;
    Token seed = target.argmax(-1);
    std::vector<Token> output{seed};
    double first = now() - begin, decode_start = now();
    if (c.stream_output && !target.eog(seed))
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
                if (!c.diagnostics)
                    continue;
                auto logits = target.logits(int(i));
                int best = choices.back(), second = best == 0 ? 1 : 0;
                for (int j = 0; j < int(logits.size()); ++j)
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
                if (c.stream_output && !target.eog(x))
                    std::cout << target.piece(x) << std::flush;
            }
            double recovery = now();
            if (!v.stop)
                rollback(target, v, pos, linear);
            trace.add("target_recovery", recovery, round);
            round_records.push_back({round, t.nodes.size(), v.tokens.size(), v.accepted, pos, v.key.node,
                                     v.key.bonus, hit, waiting, verify_ms, std::move(choices),
                                     std::move(confidence)});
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
    const double finished = now();
    double elapsed = finished - decode_start;
    // Formatting, token-to-text conversion and buffered output are outside timing.
    for (auto &r : round_records) {
        Json record = {{"round", r.round},
                       {"tree_nodes", r.nodes},
                       {"accepted", r.accepted},
                       {"committed", r.committed},
                       {"hit", r.hit == Hit::Full      ? "full"
                               : r.hit == Hit::Partial ? "partial"
                                                       : "miss"},
                       {"wait_ms", r.waiting},
                       {"verify_ms", r.verify_ms},
                       {"kv_position_before", r.pos},
                       {"outcome_node", r.outcome_node},
                       {"bonus", r.bonus},
                       {"target_choices", std::move(r.choices)}};
        if (c.diagnostics)
            record["target_confidence"] = std::move(r.confidence);
        report["rounds"].push_back(std::move(record));
    }
    if (!c.stream_output) {
        for (Token x : output)
            if (!target.eog(x))
                std::cout << target.piece(x);
        std::cout << std::flush;
    }
    report["prompt_tokens"] = prompt;
    report["output_tokens"] = output;
    report["prefill_ms"] = prefill;
    report["ttft_ms"] = first;
    report["decode_ms"] = elapsed;
    report["decode_tokens"] = output.size() - 1;
    report["decode_tokens_per_second"] = elapsed > 0 ? (output.size() - 1) * 1000.0 / elapsed : 0;
    report["generation_ms"] = finished - begin;
    report["events"] = trace.serialize();
    report["overlap_ms"] = overlap(report["events"]);
    struct rusage usage {};
    getrusage(RUSAGE_SELF, &usage);
    report["peak_rss_bytes"] = usage.ru_maxrss;
#ifndef __APPLE__
    report["peak_rss_bytes"] = uint64_t(usage.ru_maxrss) * 1024;
#endif
    report["model_tensor_bytes"] = {{"target", target.tensor_bytes()},
                                    {"draft", draft ? draft->tensor_bytes() : 0}};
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
    for (auto &e : report["events"]) {
        std::string name = e["name"];
        sums[name] = sums.value(name, 0.0) + e["end_ms"].get<double>() - e["start_ms"].get<double>();
    }
    report["event_totals_ms"] = sums;
    report["draft_top_ms"] = draft ? draft->top_ms : 0;
    report["timing_note"] = "Decode excludes the first target token and includes initial drafting and final "
                            "worker drain. Buffered output and report serialization are excluded. Self-check "
                            "timings are diagnostic only. Host forward intervals "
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
