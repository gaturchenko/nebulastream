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

#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>
#include <Identifiers/Identifiers.hpp>

namespace NES
{

/// What an inference operator runs with: its batch size and whether it runs the int8 variant of its model.
struct InferenceSetting
{
    uint64_t batchSize = 1;
    bool int8 = false;

    bool operator==(const InferenceSetting&) const = default;
};

/// What happened to the runtimes of an inference operator, for measuring what a switch costs.
struct InferenceSwitchEvent
{
    enum class Kind : uint8_t
    {
        /// The runtimes of the initial setting were compiled when the query started.
        Initial,
        /// The runtimes of `to` were compiled and replaced those of `from`, which the worker threads may still use.
        Swapped,
        /// The last worker thread let go of the runtimes of `from`, so they were freed.
        Released,
    };

    Kind kind = Kind::Initial;
    InferenceSetting from;
    InferenceSetting to;
    /// The number of runtimes in a set, one per worker thread.
    uint64_t runtimes = 0;
    std::chrono::system_clock::time_point time = std::chrono::system_clock::now();
    /// Initial and Swapped: how long compiling took. Released: how long after the swap.
    std::chrono::milliseconds duration{0};
    /// The resident memory of the process before the compilation (Initial, Swapped), -1 otherwise.
    int64_t residentBytesBefore = -1;
    /// The resident memory after the compilation (Initial, Swapped) or after the runtimes were freed (Released).
    int64_t residentBytesAfter = -1;
};

/// The switch events of an operator, written by the operator and read by the optimizer.
/// Keeps the log after the operator is gone to collect the events of its last actions, e.g., runtimes freed when the query ended.
class InferenceSwitchLog
{
public:
    void push(InferenceSwitchEvent event)
    {
        const std::scoped_lock lock(mutex);
        events.push_back(event);
    }

    [[nodiscard]] std::vector<InferenceSwitchEvent> take()
    {
        const std::scoped_lock lock(mutex);
        return std::exchange(events, {});
    }

private:
    std::mutex mutex;
    std::vector<InferenceSwitchEvent> events;
};

/// The knobs of a running inference operator, through which an adaptive optimizer on the worker switches its setting
/// without stopping the query. Implemented by the operator's runtimes, thread-safe.
class InferenceOperatorControl
{
public:
    virtual ~InferenceOperatorControl() = default;

    [[nodiscard]] virtual OperatorId getOperatorId() const = 0;

    /// The batch sizes the operator can switch between, ascending. The largest is the batch size it was compiled with.
    [[nodiscard]] virtual std::vector<uint64_t> getCandidateBatchSizes() const = 0;

    [[nodiscard]] virtual bool hasInt8Variant() const = 0;

    /// How far the mean confidence may drop below that of the model while the int8 variant runs, if the model declares it.
    [[nodiscard]] virtual std::optional<double> getMaxConfidenceDrop() const = 0;

    [[nodiscard]] virtual InferenceSetting getActiveSetting() const = 0;

    /// Whether a requested setting is still being prepared.
    [[nodiscard]] virtual bool isSwitching() const = 0;

    /// Prepares the runtimes of `setting` in the background and switches to them once they are ready, between two model calls.
    /// Returns false, and changes nothing if a switch is in progress, the operator does not run, or it cannot run `setting`.
    virtual bool requestSetting(InferenceSetting setting) = 0;

    [[nodiscard]] virtual std::shared_ptr<InferenceSwitchLog> getSwitchLog() const = 0;
};

}
