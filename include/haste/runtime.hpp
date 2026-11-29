#pragma once
#include "haste/core.hpp"
#include "haste/device.hpp"
#include "haste/engine.hpp"
#include <memory>
#include <string>

namespace haste {
struct Row {
    Token token;
    int pos;
    std::vector<int> seqs;
    bool output = true;
};

// Synchronous execution boundary. Each worker exclusively owns its Runtime and KV
// state. decode() completes device work before logits or KV state are consumed.
// The scheduler never sees a Metal/Vulkan handle or assumes UMA coherence.
class Runtime {
  public:
    explicit Runtime(int nseq) : sequences(nseq) {}
    virtual ~Runtime() = default;
    Runtime(const Runtime &) = delete;
    Runtime &operator=(const Runtime &) = delete;
    const int sequences;
    double top_ms = 0;
    std::string backend, device_name, description;
    virtual void clear() = 0;
    virtual void remove(int seq, int begin = -1) = 0;
    virtual void copy(int from, int to) = 0;
    virtual void keep(int seq) = 0;
    virtual void decode(const std::vector<Row> &rows) = 0;
    virtual std::vector<Token> tokenize(const std::string &s) = 0;
    virtual std::string piece(Token token) = 0;
    virtual bool eog(Token token) = 0;
    virtual Token argmax(int row) = 0;
    virtual std::vector<float> logits(int row) = 0;
    virtual std::vector<Candidate> top(int row, int k) = 0;
    virtual void prefill(const std::vector<Token> &tokens, int seq = 0) = 0;
    virtual void check_compatible(Runtime &other) = 0;
    virtual uint64_t tensor_bytes() const = 0;
};
void initialize_backends(const Config &config);
void list_devices();
std::unique_ptr<Runtime> make_runtime(const std::string &path, const std::string &device,
                                      const Config &config, int sequences, int cells);
} // namespace haste
