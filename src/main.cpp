#include "haste/engine.hpp"
#include "haste/runtime.hpp"
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
int main(int argc, char **argv) {
    try {
        haste::Config c;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--help") {
                std::cout << "haste-cli --mode ar|sd-chain|sd-tree|ssd|haste --target MODEL --draft MODEL\n  "
                             "--target-device cpu|metal[:N]|vulkan[:N] --draft-device DEVICE --prompt TEXT | "
                             "--prompt-file FILE --json FILE\n  "
                             "--threads 8 --context 4096 --tokens 64 --depth 4 --top-k 2 --beam 4 --nodes 16 "
                             "--fanout 8 --draft-softmax scalar|accelerate --chain-kv linear|tree --cpu-poll "
                             "-1 --draft-threads 0 --cpu-kernels reference|optimized --vulkan-kernels "
                             "accurate|optimized\n  --list-devices: list available execution devices\n  "
                             "--diagnostics: include per-row logit confidence (adds overhead)\n  "
                             "--stream-output: emit tokens during generation (default: buffer)\n  "
                             "--self-check: compare tree forward logits with independent paths\n";
                return 0;
            }
            if (a == "--list-devices") {
                haste::list_devices();
                return 0;
            }
            if (a == "--diagnostics" || a == "--stream-output") {
                if (a == "--diagnostics")
                    c.diagnostics = true;
                else
                    c.stream_output = true;
                continue;
            }
            if (a == "--self-check") {
                c.self_check = true;
                continue;
            }
            if (++i == argc)
                throw std::runtime_error("missing value for " + a);
            std::string v = argv[i];
            if (a == "--mode")
                c.mode = v;
            else if (a == "--target")
                c.target = v;
            else if (a == "--draft")
                c.draft = v;
            else if (a == "--target-device")
                c.device = v;
            else if (a == "--draft-device")
                c.draft_device = v;
            else if (a == "--prompt")
                c.prompt = v;
            else if (a == "--json")
                c.json = v;
            else if (a == "--prompt-file") {
                std::ifstream f(v);
                if (!f)
                    throw std::runtime_error("cannot read prompt");
                std::ostringstream s;
                s << f.rdbuf();
                c.prompt = s.str();
            } else if (a == "--threads")
                c.threads = std::stoi(v);
            else if (a == "--draft-threads")
                c.draft_threads = std::stoi(v);
            else if (a == "--draft-softmax")
                c.draft_softmax = v;
            else if (a == "--chain-kv")
                c.chain_kv = v;
            else if (a == "--cpu-poll")
                c.cpu_poll = std::stoi(v);
            else if (a == "--vulkan-kernels")
                c.vulkan_kernels = v;
            else if (a == "--cpu-kernels")
                c.cpu_kernels = v;
            else if (a == "--context")
                c.context = std::stoi(v);
            else if (a == "--tokens")
                c.tokens = std::stoi(v);
            else if (a == "--depth")
                c.depth = std::stoi(v);
            else if (a == "--top-k")
                c.topk = std::stoi(v);
            else if (a == "--beam")
                c.beam = std::stoi(v);
            else if (a == "--nodes")
                c.nodes = std::stoi(v);
            else if (a == "--fanout")
                c.fanout = std::stoi(v);
            else
                throw std::runtime_error("unknown option " + a);
        }
        return haste::run(c);
    } catch (const std::exception &e) {
        std::cerr << "haste: " << e.what() << '\n';
        return 1;
    }
}
