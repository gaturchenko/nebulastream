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

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <Identifiers/Identifiers.hpp>

namespace NES
{

/// The state of a worker at one point in time: cumulative counters of its worker threads, and gauges.
struct WorkerSnapshot
{
    /// Every task the worker threads executed, including the control tasks, e.g., starting a pipeline.
    uint64_t tasks = 0;
    /// Includes the elapsed time of the tasks in progress, so a long task counts in the windows it runs in
    uint64_t busyNanos = 0;

    /// Gauges are not cumulative, -1 if no gauge provider is set.
    int64_t threads = -1;
    int64_t queuedInternalTasks = -1;
    int64_t queuedAdmissionTasks = -1;
    int64_t availableBuffers = -1;
    int64_t pooledBuffers = -1;
    int64_t unpooledBuffers = -1;
    /// The resident memory of the process, filled by the sampler.
    int64_t residentBytes = -1;

    [[nodiscard]] uint64_t events() const { return tasks; }

    [[nodiscard]] WorkerSnapshot operator-(const WorkerSnapshot& earlier) const;
};

/// Counts the busy time of the worker threads of a worker, and reads gauges of the worker, e.g., of its task queue.
class WorkerStatistics
{
public:
    /// Fills the gauges of a snapshot.
    using GaugeProvider = std::function<void(WorkerSnapshot&)>;

    /// Prepares the counters of `numberOfWorkerThreads` workers.
    /// The time of a task in progress is only exact if no two workers share a slot.
    void setup(size_t numberOfWorkerThreads);

    /// Brackets the execution of a task by `worker`.
    void startTask(WorkerThreadId worker);
    void finishTask(WorkerThreadId worker);

    /// The provider is called by `snapshot`, so whoever sets it must reset it before the gauges it reads are destroyed.
    void setGaugeProvider(GaugeProvider provider);
    void resetGaugeProvider();

    [[nodiscard]] WorkerSnapshot snapshot() const;

private:
    struct alignas(64) Slot
    {
        std::atomic<uint64_t> tasks{0};
        std::atomic<uint64_t> busyNanos{0};
        /// Steady-clock nanoseconds since which the worker executes its current task, zero if it is idle.
        std::atomic<int64_t> taskStart{0};
    };

    std::once_flag setupOnce;
    std::unique_ptr<Slot[]> slots;
    size_t numberOfSlots = 0;

    mutable std::mutex gaugeMutex;
    GaugeProvider gaugeProvider;
};

}
