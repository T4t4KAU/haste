#include "haste/core.hpp"
#include "haste/device.hpp"
#include <iostream>
#include <thread>
using namespace haste;
static void check(bool x) {
    if (!x)
        throw std::runtime_error("test failure");
}
int main() {
    check(parse_device("cpu").registry == "CPU");
    check(parse_device("metal").registry == "MTL");
    check(parse_device("vulkan:2").registry == "Vulkan" && parse_device("vulkan:2").index == 2);
    for (const auto *invalid : {"cuda", "cpu:0", "vulkan:", "vulkan:-1", "hip", "hip:0", "metal:0:1"}) {
        bool rejected = false;
        try {
            parse_device(invalid);
        } catch (const std::exception &) {
            rejected = true;
        }
        check(rejected);
    }
    Tree t;
    t.nodes = {{10, -1, 1, 1, .6, {{30, .8}, {31, .2}}},
               {20, -1, 1, 2, .4, {{40, .9}}},
               {30, 0, 2, 3, .48, {{50, 1}}}};
    t.next = {{10, .6}, {20, .4}, {99, .1}};
    t.validate();
    check(t.path(2) == std::vector<int>({0, 2}));
    check(t.child(-1, 20) == 1);
    auto no = [](Token) { return false; };
    auto v = walk(t, {10, 30, 40, 50}, 7, 10, no);
    check(v.tokens == std::vector<Token>({10, 30, 50}) && v.accepted == 2 && v.key == OutcomeKey{7, 2, 50});
    v = walk(t, {99, 30, 40, 50}, 7, 10, no);
    check(v.accepted == 0 && v.tokens == std::vector<Token>{99} && v.key.node == -1);
    v = walk(t, {20, 30, 40, 50}, 7, 10, no);
    check(v.key.node == 1 && v.tokens == std::vector<Token>({20, 40}));
    check(!(OutcomeKey{7, 0, 40} == OutcomeKey{7, 1, 40}));
    check(!(OutcomeKey{7, 0, 40} == OutcomeKey{8, 0, 40}));
    check(walk(t, {10, 30, 40, 50}, 7, 1, no).tokens.size() == 1);
    check(walk(t, {10, 30, 40, 50}, 7, 10, [](Token x) { return x == 30; }).stop);
    auto p = predict(t, 7, 8, 2);
    for (auto x : p)
        check(t.child(x.key.node, x.key.bonus) < 0);
    check(classify(nullptr) == Hit::Miss);
    Tree e;
    check(classify(&e) == Hit::Miss);
    check(classify(&t) == Hit::Partial);
    t.complete = true;
    check(classify(&t) == Hit::Full);
    Tree bad = t;
    bad.nodes[0].parent = 1;
    bool caught = false;
    try {
        bad.validate();
    } catch (...) {
        caught = true;
    }
    check(caught);
    Mailbox<int> q;
    std::thread worker([&] {
        for (int i = 0; i < 100; ++i)
            q.put(i);
        q.close();
    });
    for (int i = 0; i < 100; ++i)
        check(q.take() == i);
    check(!q.take());
    worker.join();
    Mailbox<int> fail;
    fail.close(std::make_exception_ptr(std::runtime_error("expected")));
    caught = false;
    try {
        fail.take();
    } catch (...) {
        caught = true;
    }
    check(caught);
    // Both simulated devices must start before either can finish.
    Mailbox<int> target_started, draft_started, finished;
    std::thread target([&] {
        target_started.put(1);
        check(draft_started.take() == 2);
        finished.put(3);
    });
    std::thread draft([&] {
        draft_started.put(2);
        check(target_started.take() == 1);
    });
    check(finished.take() == 3);
    target.join();
    draft.join();
    Mailbox<int> cancellation;
    std::thread waiting([&] { check(!cancellation.take()); });
    cancellation.close();
    waiting.join();
    Tree short_tree = t;
    short_tree.complete = false;
    short_tree.nodes.resize(2);
    short_tree.validate();
    check(classify(&short_tree) == Hit::Partial);
    auto short_result = walk(short_tree, {10, 30, 40}, 9, 20, no);
    check(short_result.tokens == std::vector<Token>({10, 30}) && short_result.key.node == 0);
    check(walk(Tree{}, {42}, 10, 1, no).stop);
    std::cout << "core tests passed\n";
}
