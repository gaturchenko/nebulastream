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

#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>
#include <Identifiers/Identifiers.hpp>
#include <RuntimeStatistics/InferenceOperatorControl.hpp>
#include <RuntimeStatistics/InferenceOperatorStatistics.hpp>
#include <RuntimeStatistics/PipelineStatistics.hpp>
#include <RuntimeStatistics/SinkStatistics.hpp>
#include <RuntimeStatistics/WorkerStatistics.hpp>
#include <BackpressureManager.hpp>

namespace NES
{

/// The runtime statistics of the queries of one worker, read by the worker's sampler and optimizer.
/// Operators register their statistics when their pipeline is set up.
/// Registering and reading take a lock, writing into registered statistics does not.
class RuntimeStatisticsRegistry
{
public:
    struct QueryStatistics
    {
        std::vector<std::shared_ptr<InferenceOperatorStatistics>> inferenceOperators;
        std::vector<std::shared_ptr<SinkStatistics>> sinks;
        std::vector<std::shared_ptr<PipelineStatistics>> pipelines;
        /// Null if the query has no backpressure manager, e.g., in a test.
        std::shared_ptr<const BackpressureManager> backpressure;
        /// The knobs of the inference operators, which expire with their operators.
        std::vector<std::weak_ptr<InferenceOperatorControl>> inferenceControls;
    };

    /// Registers statistics that are set up, registering the same statistics twice has no effect.
    void registerInferenceOperator(QueryId queryId, std::shared_ptr<InferenceOperatorStatistics> statistics);
    void registerSink(QueryId queryId, std::shared_ptr<SinkStatistics> statistics);
    void registerPipeline(QueryId queryId, std::shared_ptr<PipelineStatistics> statistics);
    void registerBackpressure(QueryId queryId, std::shared_ptr<const BackpressureManager> backpressure);
    void registerInferenceControl(QueryId queryId, std::weak_ptr<InferenceOperatorControl> control);

    /// The statistics of all queries stay valid after their query was removed.
    [[nodiscard]] std::unordered_map<QueryId, QueryStatistics> collect() const;

    void removeQuery(QueryId queryId);

    /// The statistics of the worker threads, which outlive all queries.
    [[nodiscard]] WorkerStatistics& getWorkerStatistics() { return worker; }

private:
    mutable std::mutex mutex;
    std::unordered_map<QueryId, QueryStatistics> queries;
    WorkerStatistics worker;
};

}
