// SPDX-FileCopyrightText: © 2026 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0
//
// Tests holder_questions.hpp without a chip: single conversations, then every sequence of questions up to a length,
// against the rule that the device isn't touched while a model may use its queue.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror holder_questions_check.cpp -o holder_questions_check

#include "holder_questions.hpp"

#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

using namespace hold_card;
using State = Holder::State;

namespace {

int failures = 0;

void expect(const std::string& got, const std::string& wanted, int line) {
    if (got != wanted) {
        std::printf("line %d: got \"%s\", expected \"%s\"\n", line, got.c_str(), wanted.c_str());
        ++failures;
    }
}
#define HPX_EXPECT(got, wanted) expect(got, wanted, __LINE__)

struct TestDevice final : HeldDevice {
    enum class Fail { no, check, halfway };
    Fail fail = Fail::no;
    int fails_from = 0;  // halfway: from this operation on
    int session = 1, touched = 0;
    bool open = true, used = false, readable = true;
    bool taken_back = false, closed_wrongly = false;
    std::string path, weights;
    int lists = 0;  // of weights that were written

    bool fresh() override {
        if (!readable) {
            throw std::runtime_error("can't be read");
        }
        return !used;
    }
    void take_back_unused() override {
        operation();
        taken_back = true;
    }
    void take_back(const std::string& from) override {
        path = from;
        if (fail == Fail::check) {
            throw NotGivenBack("the write pointer is\nsomewhere else");
        }
        operation();
        taken_back = true;
    }
    HandedOver hand_over() override {
        operation();
        used = false;
        taken_back = false;
        return {"s" + std::to_string(++session), "/tmp/a b/2.bin"};
    }
    // Doesn't use the queue: not one of the operations
    void write_weights(const std::string& list) override {
        if (fail == Fail::check) {
            throw std::runtime_error("two in the\nsame place");
        }
        weights = list;
        ++lists;
    }
    void close() override {
        closed_wrongly = closed_wrongly || !taken_back;
        operation();
        open = false;
    }

    bool broken = false;  // an operation failed halfway: nothing may touch the device any more

private:
    void operation() {
        if (touched++ >= fails_from && fail == Fail::halfway) {
            broken = true;
            throw std::runtime_error("broken");
        }
    }
};

void conversations() {
    {
        TestDevice device;
        Holder holder(device, {"s1", "/tmp/a b/1.bin"});
        HPX_EXPECT(holder.answer("2 promise s2"), "2 no another session is open");
        HPX_EXPECT(holder.answer("3 promise s1"), "3 yes 1 fresh /tmp/a b/1.bin");
        device.used = true;
        HPX_EXPECT(holder.answer("4 promise s1"), "4 no the promise is out already");
        HPX_EXPECT(holder.answer("5 hand-over"), "5 no the queue wasn't taken back");
        HPX_EXPECT(holder.answer("6 close"), "6 no the queue wasn't taken back");
        HPX_EXPECT(holder.answer("6 ended 1"), "6 ok");  // died: the next one takes over
        HPX_EXPECT(holder.answer("6 close"), "6 no the queue wasn't taken back");
        HPX_EXPECT(holder.answer("7 promise s1"), "7 yes 2 take-over /tmp/a b/1.bin");
        HPX_EXPECT(holder.answer("8 ended 1"), "8 no this lease isn't out");  // late, of the first model
        HPX_EXPECT(holder.answer("9 returned 2"), "9 no the file of the queue that came back is missing");
        HPX_EXPECT(holder.answer("10 returned 2 /tmp/a b/after.bin"), "10 ok");
        HPX_EXPECT(device.path, "/tmp/a b/after.bin");
        HPX_EXPECT(holder.answer("11 promise s1"), "11 no the queue isn't handed over");
        HPX_EXPECT(holder.answer("12 hand-over"), "12 ready s2");
        HPX_EXPECT(holder.answer("13 promise s1"), "13 no another session is open");
        HPX_EXPECT(holder.answer("14 promise s2"), "14 yes 3 fresh /tmp/a b/2.bin");
        HPX_EXPECT(holder.answer("15 returned 3 x"), "15 ok");
        HPX_EXPECT(holder.answer("16 close"), "16 ok");
        HPX_EXPECT(holder.answer("17 promise s2"), "17 no the queue isn't handed over");
    }
    {
        // the check fails: the lease has ended, the device can't be closed, but taken over
        TestDevice device;
        Holder holder(device, {"s1", "/tmp/a b/1.bin"});
        device.fail = TestDevice::Fail::check;
        HPX_EXPECT(holder.answer("1 promise s1"), "1 yes 1 fresh /tmp/a b/1.bin");
        device.used = true;
        HPX_EXPECT(holder.answer("2 returned 1 x"), "2 no the write pointer is somewhere else");
        HPX_EXPECT(holder.answer("3 close"), "3 no the queue wasn't taken back");
        HPX_EXPECT(holder.answer("4 promise s1"), "4 yes 2 take-over /tmp/a b/1.bin");
    }
    {
        // an unused lease, a late yes for instance: the queue stays fresh. And no promise without knowing that
        TestDevice device;
        Holder holder(device, {"s1", "/tmp/a b/1.bin"});
        HPX_EXPECT(holder.answer("1 promise s1"), "1 yes 1 fresh /tmp/a b/1.bin");
        HPX_EXPECT(holder.answer("2 ended 1"), "2 ok");
        device.readable = false;
        HPX_EXPECT(holder.answer("3 promise s1"), "3 no can't be read");
        device.readable = true;
        HPX_EXPECT(holder.answer("4 promise s1"), "4 yes 2 fresh /tmp/a b/1.bin");
        HPX_EXPECT(holder.answer("5 close"), "5 no the queue wasn't taken back");  // may be used at any time now
        HPX_EXPECT(holder.answer("6 ended 2"), "6 ok");
        device.readable = false;
        HPX_EXPECT(holder.answer("7 close"), "7 no can't be read");
        device.readable = true;
        HPX_EXPECT(holder.answer("8 close"), "8 ok");
    }
    {
        // an answer that reached nobody: only a promise in just that answer is taken back
        TestDevice device;
        Holder holder(device, {"s1", "/tmp/a b/1.bin"});
        HPX_EXPECT(holder.answer("1 promise s1"), "1 yes 1 fresh /tmp/a b/1.bin");
        holder.undelivered();
        HPX_EXPECT(holder.answer("2 ended 1"), "2 no this lease isn't out");
        HPX_EXPECT(holder.answer("3 promise s1"), "3 yes 2 fresh /tmp/a b/1.bin");
        HPX_EXPECT(holder.answer("4 close"), "4 no the queue wasn't taken back");
        holder.undelivered();
        HPX_EXPECT(holder.answer("5 close"), "5 no the queue wasn't taken back");
        HPX_EXPECT(holder.answer("6 returned 2 x"), "6 ok");
        holder.undelivered();
        HPX_EXPECT(holder.answer("7 promise s1"), "7 no the queue isn't handed over");
        HPX_EXPECT(holder.answer("8 close"), "8 ok");
    }
    {
        // failed halfway: no promise any more, and nothing touches the device
        TestDevice device;
        Holder holder(device, {"s1", "/tmp/a b/1.bin"});
        device.fail = TestDevice::Fail::halfway;
        HPX_EXPECT(holder.answer("1 promise s1"), "1 yes 1 fresh /tmp/a b/1.bin");
        HPX_EXPECT(holder.answer("2 returned 1 x"), "2 no broken");
        HPX_EXPECT(holder.answer("3 promise s1"), "3 no the queue isn't handed over");
        HPX_EXPECT(holder.answer("4 close"), "4 no the queue wasn't taken back");
        HPX_EXPECT(holder.answer("5 hand-over"), "5 no the queue wasn't taken back");
    }
    {
        // weights: only for the model that has the lease, and a list that is refused changes nothing
        TestDevice device;
        Holder holder(device, {"s1", "/tmp/a b/1.bin"});
        HPX_EXPECT(holder.answer("1 weights 1 /tmp/a b/w"), "1 no this lease isn't out");
        HPX_EXPECT(holder.answer("2 promise s1"), "2 yes 1 fresh /tmp/a b/1.bin");
        HPX_EXPECT(holder.answer("3 weights 1"), "3 no the list of the weights is missing");
        HPX_EXPECT(holder.answer("4 weights 2 /tmp/a b/w"), "4 no this lease isn't out");
        HPX_EXPECT(holder.answer("5 weights 1 /tmp/a b/w"), "5 ok");
        HPX_EXPECT(device.weights, "/tmp/a b/w");
        HPX_EXPECT(holder.answer("6 weights 1 /tmp/a b/w2"), "6 ok");  // in parts
        device.fail = TestDevice::Fail::check;
        HPX_EXPECT(holder.answer("7 weights 1 /tmp/a b/w3"), "7 no two in the same place");
        device.fail = TestDevice::Fail::no;
        HPX_EXPECT(device.weights, "/tmp/a b/w2");
        HPX_EXPECT(holder.answer("8 ended 1"), "8 ok");  // the lease was still out
        HPX_EXPECT(holder.answer("9 weights 1 /tmp/a b/w"), "9 no this lease isn't out");  // late
        HPX_EXPECT(holder.answer("10 close"), "10 ok");
        HPX_EXPECT(holder.answer("11 weights 1 /tmp/a b/w"), "11 no this lease isn't out");
    }
    {
        TestDevice device;
        Holder holder(device, {"s1", "/tmp/a b/1.bin"});
        const std::string no_number = "0 no a question starts with its number, from 1";
        for (const char* line :
             {"",
              " ",
              "promise s1",
              "0 promise s1",
              "-1 promise s1",
              "1x promise s1",
              "99999999999999999999 promise s1"}) {
            HPX_EXPECT(holder.answer(line), no_number);
        }
        for (const char* line : {"1", "1 ", "1 what", "1 close now", "1 Promise s1", "1  promise s1"}) {
            HPX_EXPECT(holder.answer(line), "1 no unknown question");
        }
        HPX_EXPECT(holder.answer("1 promise"), "1 no another session is open");
        HPX_EXPECT(holder.answer("1 promise s1 "), "1 no another session is open");
        HPX_EXPECT(holder.answer("1 ended"), "1 no this lease isn't out");
    }
}

// What a model may be doing is followed here on its own, from the answers alone
void all_sequences(int length) {
    const std::vector<std::string> questions = {
        "promise s1",
        "promise s2",
        "returned 1 x",
        "returned 2 x",
        "ended 1",
        "ended 2",
        "weights 1 x",
        "weights 2 x",
        "hand-over",
        "close"};
    struct Case {
        TestDevice::Fail fail;
        int from;
    };
    const Case cases[] = {
        {TestDevice::Fail::no, 0},
        {TestDevice::Fail::check, 0},
        {TestDevice::Fail::halfway, 0},
        {TestDevice::Fail::halfway, 1},
        {TestDevice::Fail::halfway, 2},
        {TestDevice::Fail::halfway, 3}};
    size_t sequences = 1;
    for (int i = 0; i < length; ++i) {
        sequences *= questions.size();
    }
    for (const auto& [fail, from] : cases) {
        for (size_t s = 0; s < sequences; ++s) {
            TestDevice device;
            device.fail = fail;
            device.fails_from = from;
            Holder holder(device, {"s1", "/tmp/a b/1.bin"});
            bool queue_is_ours = false;  // the runtime's: only then may the device be closed or handed over
            std::string lease;           // the one that is out
            size_t rest = s;
            for (int i = 0; i < length; ++i, rest /= questions.size()) {
                const std::string& question = questions[rest % questions.size()];
                const int touched = device.touched, lists = device.lists;
                const bool used = device.used, broken = device.broken;
                const std::string answer = holder.answer("1 " + question);
                const bool yes = answer.rfind("1 no ", 0) != 0;
                const bool ends_lease = !lease.empty() && question.rfind("returned " + lease + " ", 0) == 0;
                bool good = !device.closed_wrongly && (!broken || device.touched == touched);
                if (device.touched != touched) {
                    const bool asks_for_it = question == "hand-over" || question == "close";
                    good = good && (ends_lease || (queue_is_ours && lease.empty() && asks_for_it) ||
                                    (question == "close" && lease.empty() && !used));
                }
                // weights go to the device only for the lease that is out, and never to a broken device
                const bool for_lease = !lease.empty() && question == "weights " + lease + " x";
                good = good && (device.lists == lists || (for_lease && !broken && device.lists == lists + 1));
                if (question.rfind("promise", 0) == 0 && yes) {
                    good = good && lease.empty() && !queue_is_ours && device.open &&
                           (answer.find(used ? " take-over " : " fresh ") != std::string::npos);
                    lease = answer.substr(6, answer.find(' ', 6) - 6);
                    device.used = true;  // whoever has the promise may use the queue
                } else if (ends_lease) {
                    lease.clear();
                    queue_is_ours = yes;
                } else if (question == "ended " + lease && yes) {
                    lease.clear();
                } else if (for_lease) {
                    good = good && yes == (device.lists != lists) && device.touched == touched;
                } else if (question == "hand-over" || question == "close") {
                    good = good && (!yes || queue_is_ours || (question == "close" && lease.empty() && !used));
                    queue_is_ours = queue_is_ours && device.touched == touched;
                } else {
                    good = good && !yes;
                }
                if (!good) {
                    std::printf("sequence %zu, question %d \"%s\": \"%s\"\n", s, i, question.c_str(), answer.c_str());
                    ++failures;
                    break;
                }
            }
        }
    }
    std::printf("%zu sequences\n", std::size(cases) * sequences);
}

}  // namespace

int main(int argc, char** argv) {
    conversations();
    // another length for a build with sanitizers, which takes ten times as long
    all_sequences(argc > 1 ? std::atoi(argv[1]) : 6);
    std::printf("%d failures\n", failures);
    return failures == 0 ? 0 : 1;
}
