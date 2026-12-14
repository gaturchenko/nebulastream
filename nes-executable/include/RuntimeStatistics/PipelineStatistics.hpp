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
#include <memory>
#include <mutex>
#include <Identifiers/Identifiers.hpp>

namespace NES
{

/// The cumulative counters of a pipeline at one point in time.
struct PipelineSnapshot
{
    uint64_t tasks = 0;
    /// The tuples of the buffers the tasks of the pipeline processed.
    uint64_t tuples = 0;
    /// The time worker threads spent executing the pipeline. Emitting a buffer only queues a task for the successor, so the
    /// time of a task does not include the successor pipelines.
    uint64_t busyNanos = 0;

    [[nodiscard]] uint64_t events() const { return tasks; }

    [[nodiscard]] PipelineSnapshot operator-(const PipelineSnapshot& earlier) const;
};

/// Counts the tasks of one pipeline of a running query.
class PipelineStatistics
{
public:
    PipelineStatistics(PipelineId pipelineId, size_t numberOfWorkerThreads);

    void recordTask(WorkerThreadId worker, uint64_t tuples, std::chrono::nanoseconds busyTime);

    [[nodiscard]] PipelineSnapshot snapshot() const;

    [[nodiscard]] PipelineId getPipelineId() const { return pipelineId; }

private:
    struct alignas(64) Slot
    {
        std::atomic<uint64_t> tasks{0};
        std::atomic<uint64_t> tuples{0};
        std::atomic<uint64_t> busyNanos{0};
    };

    PipelineId pipelineId;
    std::unique_ptr<Slot[]> slots;
    size_t numberOfSlots;
};

}
