#pragma once
#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <vector>
namespace haste {
using Token = int32_t;
struct Candidate {
    Token token;
    double probability;
};
struct Node {
    Token token = 0;
    int parent = -1, depth = 0, seq = -1;
    double score = 1;
    std::vector<Candidate> next;
};
struct Tree {
    std::vector<Node> nodes;
    std::vector<Candidate> next;
    int root_seq = -1, prefix_size = 0;
    bool complete = false;
    int seq(int node) const {
        return node < 0 ? root_seq : nodes.at(node).seq;
    }
    int depth(int node) const {
        return node < 0 ? 0 : nodes.at(node).depth;
    }
    int child(int parent, Token t) const {
        for (size_t i = 0; i < nodes.size(); ++i)
            if (nodes[i].parent == parent && nodes[i].token == t)
                return int(i);
        return -1;
    }
    std::vector<int> path(int node) const {
        std::vector<int> p;
        while (node >= 0) {
            p.push_back(node);
            node = nodes.at(node).parent;
        }
        std::reverse(p.begin(), p.end());
        return p;
    }
    void validate() const {
        for (size_t i = 0; i < nodes.size(); ++i) {
            const auto &n = nodes[i];
            if (n.parent < -1 || n.parent >= int(i) || n.depth != depth(n.parent) + 1)
                throw std::runtime_error("invalid tree ancestry");
            for (size_t j = 0; j < i; ++j)
                if (nodes[j].parent == n.parent && nodes[j].token == n.token)
                    throw std::runtime_error("duplicate sibling");
        }
    }
};
struct OutcomeKey {
    uint64_t round = 0;
    int node = -1;
    Token bonus = 0;
    bool operator==(const OutcomeKey &o) const {
        return round == o.round && node == o.node && bonus == o.bonus;
    }
};
struct Prediction {
    OutcomeKey key;
    double score;
};
inline std::vector<Prediction> predict(const Tree &t, uint64_t round, int fanout, int topk) {
    std::vector<Prediction> all;
    for (int node = -1; node < int(t.nodes.size()); ++node) {
        const auto &next = node < 0 ? t.next : t.nodes[node].next;
        int count = 0;
        for (auto c : next) {
            if (t.child(node, c.token) >= 0)
                continue;
            all.push_back({{round, node, c.token}, (node < 0 ? 1 : t.nodes[node].score) * c.probability});
            if (++count >= topk)
                break;
        }
    }
    std::stable_sort(all.begin(), all.end(), [](auto &a, auto &b) { return a.score > b.score; });
    if (int(all.size()) > fanout)
        all.resize(fanout);
    return all;
}
struct Verification {
    OutcomeKey key;
    std::vector<Token> tokens;
    int accepted = 0;
    bool stop = false;
};
template <class Eog>
Verification walk(const Tree &t, const std::vector<Token> &choices, uint64_t round, int remaining, Eog eog) {
    if (choices.size() != t.nodes.size() + 1 || remaining < 1)
        throw std::runtime_error("invalid verification input");
    Verification v;
    v.key.round = round;
    int node = -1;
    while (int(v.tokens.size()) < remaining) {
        Token token = choices.at(node + 1);
        v.tokens.push_back(token);
        int child = t.child(node, token);
        if (eog(token) || int(v.tokens.size()) == remaining) {
            if (child >= 0) {
                node = child;
                ++v.accepted;
            }
            v.stop = true;
            break;
        }
        if (child < 0) {
            v.key.node = node;
            v.key.bonus = token;
            return v;
        }
        node = child;
        ++v.accepted;
    }
    v.key.node = node;
    v.key.bonus = v.tokens.back();
    return v;
}
enum class Hit { Miss, Partial, Full };
inline Hit classify(const Tree *t) {
    return !t || t->nodes.empty() ? Hit::Miss : (t->complete ? Hit::Full : Hit::Partial);
}
template <class T> class Mailbox {
    std::mutex mutex;
    std::condition_variable cv;
    std::optional<T> value;
    bool closed = false;
    std::exception_ptr error;

  public:
    void put(T v) {
        std::unique_lock<std::mutex> l(mutex);
        cv.wait(l, [&] { return closed || !value; });
        if (closed) {
            if (error)
                std::rethrow_exception(error);
            throw std::runtime_error("mailbox closed");
        }
        value = std::move(v);
        cv.notify_all();
    }
    std::optional<T> take(bool wait = true) {
        std::unique_lock<std::mutex> l(mutex);
        if (wait)
            cv.wait(l, [&] { return value || closed; });
        if (error)
            std::rethrow_exception(error);
        if (!value)
            return {};
        auto v = std::move(value);
        value.reset();
        cv.notify_all();
        return v;
    }
    void close(std::exception_ptr e = {}) {
        std::lock_guard<std::mutex> l(mutex);
        closed = true;
        if (e && !error)
            error = e;
        cv.notify_all();
    }
};
} // namespace haste
