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
#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <Configuration/WorkerConfiguration.hpp>
#include <Configurations/ConfigField.hpp>
#include <Configurations/InstantiatedConfigValue.hpp>
#include <Schema/Schema.hpp>
#include <Schema/SchemaFwd.hpp>
#include <Util/Logger/LogLevel.hpp>

namespace NES
{

/// How the worker samples the runtime statistics of its queries (see RuntimeStatisticsSampler).
struct RuntimeStatisticsOptions
{
    std::chrono::milliseconds interval{100};
    std::chrono::milliseconds retention{60000};
    /// The windows of the statistics cover at least `minimumEvents` events and `minimumSpan`, and at most `maximumSpan`.
    uint64_t minimumEvents = 32;
    std::chrono::milliseconds minimumSpan{500};
    std::chrono::milliseconds maximumSpan{30000};
    /// If not empty, the samples are written to `<outputPrefix>_inference.csv` and `<outputPrefix>_latency.csv`.
    std::filesystem::path outputPrefix;
};

/// How the worker's adaptive controller switches the batch size and model of its inference operators (see
/// AdaptiveController and AdaptivePolicy).
struct AdaptiveControllerOptions
{
    std::chrono::milliseconds interval{500};
    double overloadUtilization = 0.9;
    double underloadUtilization = 0.6;
    uint64_t overloadEvaluations = 2;
    uint64_t underloadEvaluations = 20;
    std::chrono::milliseconds cooldown{5000};
    double defaultMaxConfidenceDrop = 0.05;
    /// For testing: if positive, ignore the statistics and cycle every operator through all of its batch sizes, and also
    /// its int8 variant if `cycleInt8`, switching every `cycle`.
    std::chrono::milliseconds cycle{0};
    bool cycleInt8 = false;
};

struct SingleNodeWorkerConfiguration
{
    /// Root schema of the worker CLI: top-level fields are unprefixed, the worker sub-schema
    /// nests under `worker.*` as in the old option tree.
    static Schema<QualifiedErasedConfigField, Ordered> getConfigSchema();

    SingleNodeWorkerConfiguration() = delete;

    SingleNodeWorkerConfiguration(
        std::string dataAddress,
        std::string grpcAddressUri,
        bool enableGoogleEventTrace,
        WorkerConfiguration workerConfiguration,
        LogLevel logLevel)
        : dataAddress(std::move(dataAddress))
        , grpcAddressUri(std::move(grpcAddressUri))
        , enableGoogleEventTrace(enableGoogleEventTrace)
        , workerConfiguration(std::move(workerConfiguration))
        , logLevel(logLevel)
    {
    }

    /// Data-plane address. This is the {Hostname}:{PORT}
    std::string dataAddress;

    /// GRPC Server Address URI. By default, it binds to any address and listens on port 8080
    std::string grpcAddressUri;

    /// Enable Google Event Trace logging (Chrome tracing format)
    bool enableGoogleEventTrace;

    WorkerConfiguration workerConfiguration;
    LogLevel logLevel;

    /// Set if the worker collects runtime statistics of its queries.
    std::optional<RuntimeStatisticsOptions> runtimeStatistics;

    /// Set if the worker adapts its inference operators at runtime. Implies runtime statistics.
    std::optional<AdaptiveControllerOptions> adaptiveController;

    static SingleNodeWorkerConfiguration fromConfig(const InstantiatedConfig& config);
};
}
