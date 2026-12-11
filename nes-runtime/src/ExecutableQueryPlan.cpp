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

#include <ExecutableQueryPlan.hpp>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <memory>
#include <ostream>
#include <ranges>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>
#include <Identifiers/Identifiers.hpp>
#include <Runtime/AbstractBufferProvider.hpp>
#include <Runtime/TupleBuffer.hpp>
#include <RuntimeStatistics/RuntimeStatisticsRegistry.hpp>
#include <RuntimeStatistics/SinkStatistics.hpp>
#include <Sinks/SinkProvider.hpp>
#include <Sources/SourceHandle.hpp>
#include <Sources/SourceProvider.hpp>
#include <Time/Timestamp.hpp>
#include <Util/Overloaded.hpp>
#include <BackpressureManager.hpp>
#include <CompiledQueryPlan.hpp>
#include <ErrorHandling.hpp>
#include <ExecutablePipelineStage.hpp>
#include <PipelineExecutionContext.hpp>

namespace NES
{

std::ostream& operator<<(std::ostream& os, const ExecutableQueryPlan& instantiatedQueryPlan)
{
    std::function<void(const std::weak_ptr<ExecutablePipeline>&, size_t)> printNode
        = [&os, &printNode](const std::weak_ptr<ExecutablePipeline>& weakPipeline, size_t indent)
    {
        auto pipeline = weakPipeline.lock();
        os << std::string(indent * 4, ' ') << *pipeline->stage << "(" << pipeline->id << ")" << '\n';
        for (const auto& successor : pipeline->successors)
        {
            printNode(successor, indent + 1);
        }
    };

    for (const auto& [source, successors] : instantiatedQueryPlan.sources)
    {
        os << *source << '\n';
        for (const auto& successor : successors)
        {
            printNode(successor, 1);
        }
    }
    return os;
}

namespace
{
/// Measures the latency of the buffers a sink receives if the worker collects runtime statistics, and otherwise only
/// forwards them. The latency of a buffer is the time since its creation timestamp, see `SinkStatistics`.
class SinkLatencyStage final : public ExecutablePipelineStage
{
public:
    SinkLatencyStage(std::unique_ptr<ExecutablePipelineStage> sink, const PipelineId pipelineId)
        : sink(std::move(sink)), statistics(std::make_shared<SinkStatistics>(pipelineId))
    {
    }

    void start(PipelineExecutionContext& pipelineExecutionContext) override
    {
        sink->start(pipelineExecutionContext);
        if (auto* registry = pipelineExecutionContext.getRuntimeStatistics())
        {
            statistics->setup(pipelineExecutionContext.getNumberOfWorkerThreads());
            registry->registerSink(pipelineExecutionContext.getQueryId(), statistics);
            countedStatistics.store(statistics.get(), std::memory_order_release);
        }
    }

    void execute(const TupleBuffer& inputTupleBuffer, PipelineExecutionContext& pipelineExecutionContext) override
    {
        auto* counted = countedStatistics.load(std::memory_order_acquire);
        if (counted != nullptr)
        {
            counted->recordWatermark(pipelineExecutionContext.getWorkerThreadId(), inputTupleBuffer.getWatermark().getRawValue());
        }
        if (counted != nullptr && inputTupleBuffer.getNumberOfTuples() > 0)
        {
            const auto created = inputTupleBuffer.getCreationTimestampInMS().getRawValue();
            if (created == Timestamp::INITIAL_VALUE)
            {
                counted->recordUnstampedBuffer(pipelineExecutionContext.getWorkerThreadId());
            }
            else
            {
                const auto now = Timestamp::nowInMilliseconds().getRawValue();
                counted->recordBuffer(
                    pipelineExecutionContext.getWorkerThreadId(), inputTupleBuffer.getNumberOfTuples(), now > created ? now - created : 0);
            }
        }
        sink->execute(inputTupleBuffer, pipelineExecutionContext);
    }

    void stop(PipelineExecutionContext& pipelineExecutionContext) override { sink->stop(pipelineExecutionContext); }

protected:
    std::ostream& toString(std::ostream& os) const override { return os << *sink; }

private:
    std::unique_ptr<ExecutablePipelineStage> sink;
    std::shared_ptr<SinkStatistics> statistics;
    std::atomic<SinkStatistics*> countedStatistics{nullptr};
};
}

std::unique_ptr<ExecutableQueryPlan>
ExecutableQueryPlan::instantiate(CompiledQueryPlan& compiledQueryPlan, const SourceProvider& sourceProvider)
{
    std::vector<SourceWithSuccessor> instantiatedSources;

    std::unordered_map<OperatorId, std::vector<std::shared_ptr<ExecutablePipeline>>> instantiatedSinksWithSourcePredecessor;

    auto backpressure = std::make_shared<const BackpressureManager>(
        compiledQueryPlan.sources | std::views::transform([](const auto& source) { return source.originId; })
            | std::ranges::to<std::vector>(),
        compiledQueryPlan.origins);

    if (compiledQueryPlan.sinks.size() != 1)
    {
        throw NotImplemented("Currently our execution model expects exactly one sink per query plan");
    }

    auto& [pipelineId, descriptor, predecessors] = compiledQueryPlan.sinks.front();

    auto sink = ExecutablePipeline::create(pipelineId, std::make_unique<SinkLatencyStage>(lower(descriptor), pipelineId), {});
    compiledQueryPlan.pipelines.push_back(sink);
    for (const auto& predecessor : predecessors)
    {
        std::visit(
            Overloaded{
                [&](const OperatorId& source) { instantiatedSinksWithSourcePredecessor[source].push_back(sink); },
                [&](const std::weak_ptr<ExecutablePipeline>& pipeline) { pipeline.lock()->successors.push_back(sink); },
            },
            predecessor);
    }


    for (auto [originId, operatorId, descriptor, successors] : compiledQueryPlan.sources)
    {
        std::ranges::copy(instantiatedSinksWithSourcePredecessor[operatorId], std::back_inserter(successors));
        instantiatedSources.emplace_back(
            sourceProvider.lower(originId, backpressure->getListener(originId), descriptor), std::move(successors));
    }


    return std::make_unique<ExecutableQueryPlan>(
        compiledQueryPlan.queryId, compiledQueryPlan.pipelines, std::move(instantiatedSources), std::move(backpressure));
}

ExecutableQueryPlan::ExecutableQueryPlan(
    QueryId queryId,
    std::vector<std::shared_ptr<ExecutablePipeline>> pipelines,
    std::vector<SourceWithSuccessor> instantiatedSources,
    std::shared_ptr<const BackpressureManager> backpressure)
    : queryId(std::move(queryId))
    , pipelines(std::move(pipelines))
    , sources(std::move(instantiatedSources))
    , backpressure(std::move(backpressure))
{
}
}
