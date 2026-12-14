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

#include <RuntimeStatistics/PipelineStatistics.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <Identifiers/Identifiers.hpp>
#include <ErrorHandling.hpp>

namespace NES
{

PipelineSnapshot PipelineSnapshot::operator-(const PipelineSnapshot& earlier) const
{
    return {.tasks = tasks - earlier.tasks, .tuples = tuples - earlier.tuples, .busyNanos = busyNanos - earlier.busyNanos};
}

PipelineStatistics::PipelineStatistics(const PipelineId pipelineId, const size_t numberOfWorkerThreads)
    : pipelineId(pipelineId), slots(std::make_unique<Slot[]>(numberOfWorkerThreads)), numberOfSlots(numberOfWorkerThreads)
{
    PRECONDITION(numberOfWorkerThreads > 0, "pipeline statistics need at least one worker thread");
}

void PipelineStatistics::recordTask(const WorkerThreadId worker, const uint64_t tuples, const std::chrono::nanoseconds busyTime)
{
    auto& slot = slots[worker.getRawValue() % numberOfSlots];
    slot.tasks.fetch_add(1, std::memory_order_relaxed);
    slot.tuples.fetch_add(tuples, std::memory_order_relaxed);
    slot.busyNanos.fetch_add(
        static_cast<uint64_t>(std::max<std::chrono::nanoseconds::rep>(busyTime.count(), 0)), std::memory_order_relaxed);
}

PipelineSnapshot PipelineStatistics::snapshot() const
{
    PipelineSnapshot result;
    for (size_t index = 0; index < numberOfSlots; ++index)
    {
        result.tasks += slots[index].tasks.load(std::memory_order_relaxed);
        result.tuples += slots[index].tuples.load(std::memory_order_relaxed);
        result.busyNanos += slots[index].busyNanos.load(std::memory_order_relaxed);
    }
    return result;
}

}
