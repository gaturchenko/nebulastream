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

#include <SingleNodeWorkerConfiguration.hpp>

#include <chrono>
#include <cstdint>
#include <expected>
#include <string>
#include <utility>
#include <Configuration/WorkerConfiguration.hpp>
#include <Configurations/ConfigField.hpp>
#include <Configurations/ConfigLiteral.hpp>
#include <Configurations/Enums/EnumWrapper.hpp>
#include <Configurations/InstantiatedConfigValue.hpp>
#include <Configurations/Validation/EndpointValidation.hpp>
#include <Identifiers/Identifier.hpp>
#include <Schema/Schema.hpp>
#include <Schema/SchemaFwd.hpp>
#include <Util/Logger/LogLevel.hpp>
#include <Util/Logger/Logger.hpp>
#include <Util/Variant.hpp>
#include <magic_enum/magic_enum.hpp>
#include <ErrorHandling.hpp>

namespace NES
{

namespace
{

/// NOLINTBEGIN(bugprone-throwing-static-initialization)
const ConfigField<std::string> DATA_ADDRESS{
    Identifier::parse("data_address"), "Data-plane address. This is the {Hostname}:{PORT}", std::string{}};

const ConfigField<std::string> GRPC_ADDRESS_URI{
    Identifier::parse("grpc"),
    R"(The address to try to bind to the server in URI form. If the scheme name is omitted, "dns:///" is assumed. To bind to any address, please use IPv6 any, i.e., [::]:<port>, which also accepts IPv4 connections. Valid values include dns:///localhost:1234, 192.168.1.1:31416, dns:///[::1]:27182, etc.)",
    [](const ConfigLiteral& literal)
    {
        return tryGetOr<std::string>(literal, expectedType<std::string>())
            .and_then(
                [](std::string&& value) -> std::expected<std::string, Exception>
                {
                    if (!EndpointValidation{EndpointValidation::GRPC}.isValid(value))
                    {
                        return std::unexpected{InvalidConfigParameter("Invalid gRPC endpoint: {}", value)};
                    }
                    return std::move(value);
                });
    },
    std::string{"[::]:8080"}};

const ConfigField<LogLevel> LOG_LEVEL{
    Identifier::parse("log_level"),
    "Log level of the worker process. Defaults to the compiled log level.",
    [](const ConfigLiteral& literal)
    {
        return tryGetOr<std::string>(literal, expectedType<std::string>())
            .and_then(
                [](const std::string& value) -> std::expected<LogLevel, Exception>
                {
                    if (auto level = EnumWrapper{value}.asEnum<LogLevel>())
                    {
                        return *level;
                    }
                    return std::unexpected{InvalidConfigParameter("Invalid log level: {}", value)};
                });
    },
    static_cast<LogLevel>(NES_COMPILE_TIME_LOG_LEVEL),
    std::string{magic_enum::enum_name(static_cast<LogLevel>(NES_COMPILE_TIME_LOG_LEVEL))}};

const ConfigField<bool> ENABLE_GOOGLE_EVENT_TRACE{
    Identifier::parse("enable_event_trace"),
    "Enable Google Event Trace logging that generates Chrome tracing compatible JSON files for performance analysis.",
    false};

const ConfigField<bool> ENABLE_RUNTIME_STATISTICS{
    Identifier::parse("runtime_statistics"),
    "Collect runtime statistics of the queries (inference operator costs, sink latency) for the worker's optimizer.",
    false};

/// A positive number of milliseconds.
std::expected<uint64_t, Exception> parsePositiveMillis(const ConfigLiteral& literal)
{
    return tryGetOr<int64_t>(literal, expectedType<uint64_t>())
        .and_then(narrowConfigValue<int64_t, uint64_t>)
        .and_then(
            [](const uint64_t value) -> std::expected<uint64_t, Exception>
            {
                if (value == 0)
                {
                    return std::unexpected{InvalidConfigParameter("the duration must be positive")};
                }
                return value;
            });
}

const ConfigField<uint64_t> RUNTIME_STATISTICS_INTERVAL_MS{
    Identifier::parse("runtime_statistics_interval_ms"),
    "How often the runtime statistics are sampled, in milliseconds. Bounds the time resolution of their windows.",
    parsePositiveMillis,
    uint64_t{100}};

const ConfigField<uint64_t> RUNTIME_STATISTICS_RETENTION_MS{
    Identifier::parse("runtime_statistics_retention_ms"),
    "How long the samples of the runtime statistics are kept, in milliseconds.",
    parsePositiveMillis,
    uint64_t{60000}};

const ConfigField<uint64_t> RUNTIME_STATISTICS_MIN_EVENTS{
    Identifier::parse("runtime_statistics_min_events"),
    "The number of events (model calls, sink tuples) a window of the runtime statistics has to cover.",
    [](const ConfigLiteral& literal)
    { return tryGetOr<int64_t>(literal, expectedType<uint64_t>()).and_then(narrowConfigValue<int64_t, uint64_t>); },
    uint64_t{32}};

const ConfigField<uint64_t> RUNTIME_STATISTICS_MIN_SPAN_MS{
    Identifier::parse("runtime_statistics_min_span_ms"),
    "The shortest window of the runtime statistics, in milliseconds.",
    parsePositiveMillis,
    uint64_t{500}};

const ConfigField<uint64_t> RUNTIME_STATISTICS_MAX_SPAN_MS{
    Identifier::parse("runtime_statistics_max_span_ms"),
    "The longest window of the runtime statistics, in milliseconds. A window that covers fewer events is marked as insufficient.",
    parsePositiveMillis,
    uint64_t{30000}};

const ConfigField<std::string> RUNTIME_STATISTICS_OUTPUT{
    Identifier::parse("runtime_statistics_output"),
    "If set, every sample of the runtime statistics is appended to <value>_inference.csv and <value>_latency.csv.",
    std::string{}};
/// NOLINTEND(bugprone-throwing-static-initialization)

}

Schema<QualifiedErasedConfigField, Ordered> SingleNodeWorkerConfiguration::getConfigSchema()
{
    return createConfigSchema(
        DATA_ADDRESS,
        GRPC_ADDRESS_URI,
        LOG_LEVEL,
        ENABLE_GOOGLE_EVENT_TRACE,
        ENABLE_RUNTIME_STATISTICS,
        RUNTIME_STATISTICS_INTERVAL_MS,
        RUNTIME_STATISTICS_RETENTION_MS,
        RUNTIME_STATISTICS_MIN_EVENTS,
        RUNTIME_STATISTICS_MIN_SPAN_MS,
        RUNTIME_STATISTICS_MAX_SPAN_MS,
        RUNTIME_STATISTICS_OUTPUT,
        WorkerConfiguration::getConfigSchema());
}

SingleNodeWorkerConfiguration SingleNodeWorkerConfiguration::fromConfig(const InstantiatedConfig& config)
{
    SingleNodeWorkerConfiguration result{
        config.get(DATA_ADDRESS),
        config.get(GRPC_ADDRESS_URI),
        config.get(ENABLE_GOOGLE_EVENT_TRACE),
        WorkerConfiguration::fromConfig(config),
        config.get(LOG_LEVEL)};
    if (config.get(ENABLE_RUNTIME_STATISTICS))
    {
        result.runtimeStatistics = RuntimeStatisticsOptions{
            .interval = std::chrono::milliseconds(config.get(RUNTIME_STATISTICS_INTERVAL_MS)),
            .retention = std::chrono::milliseconds(config.get(RUNTIME_STATISTICS_RETENTION_MS)),
            .minimumEvents = config.get(RUNTIME_STATISTICS_MIN_EVENTS),
            .minimumSpan = std::chrono::milliseconds(config.get(RUNTIME_STATISTICS_MIN_SPAN_MS)),
            .maximumSpan = std::chrono::milliseconds(config.get(RUNTIME_STATISTICS_MAX_SPAN_MS)),
            .outputPrefix = config.get(RUNTIME_STATISTICS_OUTPUT)};
    }
    return result;
}
}
