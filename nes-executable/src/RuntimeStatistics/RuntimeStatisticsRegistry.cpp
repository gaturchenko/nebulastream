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

#include <RuntimeStatistics/RuntimeStatisticsRegistry.hpp>

#include <algorithm>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>
#include <Identifiers/Identifiers.hpp>
#include <RuntimeStatistics/InferenceOperatorStatistics.hpp>
#include <RuntimeStatistics/PipelineStatistics.hpp>
#include <RuntimeStatistics/SinkStatistics.hpp>
#include <BackpressureManager.hpp>
#include <ErrorHandling.hpp>

namespace NES
{

namespace
{
template <typename T>
void addOnce(std::vector<std::shared_ptr<T>>& registered, std::shared_ptr<T> statistics)
{
    if (std::ranges::find(registered, statistics) == registered.end())
    {
        registered.push_back(std::move(statistics));
    }
}
}

void RuntimeStatisticsRegistry::registerInferenceOperator(const QueryId queryId, std::shared_ptr<InferenceOperatorStatistics> statistics)
{
    PRECONDITION(statistics != nullptr, "statistics should not be null");
    const std::scoped_lock lock(mutex);
    addOnce(queries[queryId].inferenceOperators, std::move(statistics));
}

void RuntimeStatisticsRegistry::registerSink(const QueryId queryId, std::shared_ptr<SinkStatistics> statistics)
{
    PRECONDITION(statistics != nullptr, "statistics should not be null");
    const std::scoped_lock lock(mutex);
    addOnce(queries[queryId].sinks, std::move(statistics));
}

void RuntimeStatisticsRegistry::registerPipeline(const QueryId queryId, std::shared_ptr<PipelineStatistics> statistics)
{
    PRECONDITION(statistics != nullptr, "statistics should not be null");
    const std::scoped_lock lock(mutex);
    addOnce(queries[queryId].pipelines, std::move(statistics));
}

void RuntimeStatisticsRegistry::registerBackpressure(const QueryId queryId, std::shared_ptr<const BackpressureManager> backpressure)
{
    PRECONDITION(backpressure != nullptr, "backpressure manager should not be null");
    const std::scoped_lock lock(mutex);
    queries[queryId].backpressure = std::move(backpressure);
}

void RuntimeStatisticsRegistry::registerInferenceControl(const QueryId queryId, std::weak_ptr<InferenceOperatorControl> control)
{
    const std::scoped_lock lock(mutex);
    queries[queryId].inferenceControls.push_back(std::move(control));
}

std::unordered_map<QueryId, RuntimeStatisticsRegistry::QueryStatistics> RuntimeStatisticsRegistry::collect() const
{
    const std::scoped_lock lock(mutex);
    return queries;
}

void RuntimeStatisticsRegistry::removeQuery(const QueryId queryId)
{
    const std::scoped_lock lock(mutex);
    queries.erase(queryId);
}

}
