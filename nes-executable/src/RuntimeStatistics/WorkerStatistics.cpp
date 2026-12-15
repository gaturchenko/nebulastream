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

#include <RuntimeStatistics/WorkerStatistics.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>
#include <Identifiers/Identifiers.hpp>
#include <ErrorHandling.hpp>

namespace NES
{

WorkerSnapshot WorkerSnapshot::operator-(const WorkerSnapshot& earlier) const
{
    auto delta = *this;
    delta.tasks = tasks - earlier.tasks;
    /// A snapshot that reads a task just as it finishes may miss its last part, so the busy time is not strictly monotonic.
    delta.busyNanos = busyNanos > earlier.busyNanos ? busyNanos - earlier.busyNanos : 0;
    return delta;
}

void WorkerStatistics::setup(const size_t numberOfWorkerThreads)
{
    PRECONDITION(numberOfWorkerThreads > 0, "worker statistics need at least one worker thread");
    std::call_once(
        setupOnce,
        [this, numberOfWorkerThreads]
        {
            slots = std::make_unique<Slot[]>(numberOfWorkerThreads);
            numberOfSlots = numberOfWorkerThreads;
        });
}

namespace
{
int64_t steadyNanos()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
}

void WorkerStatistics::startTask(const WorkerThreadId worker)
{
    PRECONDITION(numberOfSlots > 0, "worker statistics were not set up");
    slots[worker.getRawValue() % numberOfSlots].taskStart.store(steadyNanos());
}

void WorkerStatistics::finishTask(const WorkerThreadId worker)
{
    auto& slot = slots[worker.getRawValue() % numberOfSlots];
    const auto start = slot.taskStart.exchange(0);
    const auto now = steadyNanos();
    /// The start is cleared before the busy time grows, so a snapshot never counts the task twice, see `snapshot`.
    slot.busyNanos.fetch_add(start != 0 && now > start ? static_cast<uint64_t>(now - start) : 0);
    slot.tasks.fetch_add(1, std::memory_order_relaxed);
}

void WorkerStatistics::setCurrentValuesReader(CurrentValuesReader reader)
{
    const std::scoped_lock lock(currentValuesMutex);
    currentValuesReader = std::move(reader);
}

void WorkerStatistics::resetCurrentValuesReader()
{
    const std::scoped_lock lock(currentValuesMutex);
    currentValuesReader = nullptr;
}

WorkerSnapshot WorkerStatistics::snapshot() const
{
    WorkerSnapshot result;
    const auto now = steadyNanos();
    for (size_t index = 0; index < numberOfSlots; ++index)
    {
        const auto& slot = slots[index];
        result.tasks += slot.tasks.load(std::memory_order_relaxed);
        /// Reads the finished time before the start: if the start is still set, the task has not added its time yet.
        result.busyNanos += slot.busyNanos.load();
        if (const auto start = slot.taskStart.load(); start != 0 && now > start)
        {
            result.busyNanos += static_cast<uint64_t>(now - start);
        }
    }
    const std::scoped_lock lock(currentValuesMutex);
    if (currentValuesReader)
    {
        currentValuesReader(result);
    }
    return result;
}

}
