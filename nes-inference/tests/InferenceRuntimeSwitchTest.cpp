/*
    Licensed under the Apache License, Version 2.0 (the "License");
    you may not use this file except in compliance with the License.
    You may obtain a copy of the License at

        https://www.apache.org/licenses/LICENSE-2.0

    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an "AS IS" BASIS,
    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    See the License for the specific language governing permissions and
    limitations under the License.
*/

/// Measures what switching the runtimes of an inference operator costs, outside the engine: compile time and resident
/// memory of a set of runtimes, one per worker thread, and whether the old set can stay in memory while the new one is
/// compiled. Skipped unless NES_SWITCH_FP32 and NES_SWITCH_INT8 name an fp32 model and its int8 variant (ONNX).
/// NES_SWITCH_THREADS (default 1) sets the runtimes per set, NES_SWITCH_CONCURRENT=1 keeps inferring on the old set while
/// the new one compiles, as the adaptive controller does, and NES_SWITCH_OUTPUT names a CSV for the measurements.

#include <InferenceRuntime.hpp>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <ranges>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <RuntimeStatistics/ProcessMemory.hpp>
#include <fmt/format.h>
#include <gtest/gtest.h>
#include <Inference.hpp>
#include <Model.hpp>

namespace NES
{

namespace
{
std::optional<std::string> environment(const char* name)
{
    /// NOLINTNEXTLINE(concurrency-mt-unsafe) read once by a single test thread
    const auto* value = std::getenv(name);
    return value == nullptr ? std::nullopt : std::optional<std::string>{value};
}

CompiledModel load(const std::string& path)
{
    auto imported = importModel(std::filesystem::path(path));
    if (!imported)
    {
        throw std::runtime_error(imported.error().message);
    }
    auto compiled = compileModel(*imported);
    if (!compiled)
    {
        throw std::runtime_error(compiled.error().message);
    }
    return std::move(*compiled);
}

struct Setting
{
    size_t batchSize;
    bool int8;
};

using RuntimeSet = std::vector<InferenceRuntime>;

std::unique_ptr<RuntimeSet> compileSet(const CompiledModel& model, const size_t batchSize, const size_t threads)
{
    auto set = std::make_unique<RuntimeSet>();
    set->reserve(threads);
    for (size_t thread = 0; thread < threads; ++thread)
    {
        set->emplace_back();
        set->back().setup(model, batchSize);
    }
    return set;
}

void inferAll(RuntimeSet& set)
{
    for (auto& runtime : set)
    {
        runtime.infer();
    }
}

double megabytes(const int64_t bytes)
{
    return static_cast<double>(bytes) / (1024.0 * 1024.0);
}
}

TEST(InferenceRuntimeSwitchTest, SwitchSequence)
{
    const auto fp32Path = environment("NES_SWITCH_FP32");
    const auto int8Path = environment("NES_SWITCH_INT8");
    if (!fp32Path || !int8Path)
    {
        GTEST_SKIP() << "Set NES_SWITCH_FP32 and NES_SWITCH_INT8 to measure switching";
    }
    const auto threads = static_cast<size_t>(std::stoul(environment("NES_SWITCH_THREADS").value_or("1")));
    const bool concurrent = environment("NES_SWITCH_CONCURRENT").value_or("0") == "1";
    const auto fp32 = load(*fp32Path);
    const auto int8 = load(*int8Path);

    std::ofstream output;
    if (const auto path = environment("NES_SWITCH_OUTPUT"))
    {
        output.open(*path);
        output << "step,threads,concurrent,from_batch_size,from_int8,to_batch_size,to_int8,compile_ms,rss_before_mb,rss_compiled_mb,"
                  "rss_inferred_mb,rss_released_mb\n";
    }

    /// NES_SWITCH_SEQUENCE lists the settings, e.g. "4f,1i,2f": batch size, then f for fp32 or i for int8.
    /// The default is the sequence of the controller's cycling test mode.
    std::vector<Setting> sequence;
    for (const auto& item : std::views::split(environment("NES_SWITCH_SEQUENCE").value_or("4f,1i,2f,2i,4f,4i,1f,4i"), ','))
    {
        const std::string text(item.begin(), item.end());
        sequence.push_back({.batchSize = std::stoul(text.substr(0, text.size() - 1)), .int8 = text.back() == 'i'});
    }
    ASSERT_FALSE(sequence.empty());
    Setting active = sequence.front();
    auto activeSet = compileSet(active.int8 ? int8 : fp32, active.batchSize, threads);
    inferAll(*activeSet);
    const auto baseline = residentMemoryBytes();
    fmt::print(
        "{} runtime(s) per set, {}; initial set resident: {:.1f} MB\n",
        threads,
        concurrent ? "concurrent" : "sequential",
        megabytes(baseline));

    for (size_t step = 1; step < sequence.size(); ++step)
    {
        const auto next = sequence.at(step);
        const auto before = residentMemoryBytes();

        /// While the new set compiles, the worker threads keep inferring on the old one.
        std::atomic<bool> compiling{true};
        std::jthread worker;
        if (concurrent)
        {
            worker = std::jthread(
                [&]
                {
                    while (compiling.load())
                    {
                        inferAll(*activeSet);
                    }
                });
        }
        const auto start = std::chrono::steady_clock::now();
        auto nextSet = compileSet(next.int8 ? int8 : fp32, next.batchSize, threads);
        const auto compileTime = std::chrono::steady_clock::now() - start;
        compiling.store(false);
        if (worker.joinable())
        {
            worker.join();
        }
        const auto compiled = residentMemoryBytes();
        ASSERT_NO_THROW(inferAll(*nextSet)) << "step " << step;
        const auto inferred = residentMemoryBytes();
        activeSet = std::move(nextSet);
        const auto released = residentMemoryBytes();

        const auto compileMs = std::chrono::duration_cast<std::chrono::milliseconds>(compileTime).count();
        fmt::print(
            "{} -> {}: compile {} ms, resident {:.1f} -> compiled {:.1f} -> inferred {:.1f} -> old freed {:.1f} MB\n",
            fmt::format("b{}{}", active.batchSize, active.int8 ? " int8" : ""),
            fmt::format("b{}{}", next.batchSize, next.int8 ? " int8" : ""),
            compileMs,
            megabytes(before),
            megabytes(compiled),
            megabytes(inferred),
            megabytes(released));
        if (output.is_open())
        {
            output << fmt::format(
                "{},{},{},{},{},{},{},{},{:.1f},{:.1f},{:.1f},{:.1f}\n",
                step,
                threads,
                concurrent ? 1 : 0,
                active.batchSize,
                active.int8 ? 1 : 0,
                next.batchSize,
                next.int8 ? 1 : 0,
                compileMs,
                megabytes(before),
                megabytes(compiled),
                megabytes(inferred),
                megabytes(released));
        }
        active = next;
    }
}

}
