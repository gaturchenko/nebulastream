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
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>

namespace NES
{

/// A cumulative snapshot and when it was taken.
template <typename Snapshot>
struct TimedSnapshot
{
    std::chrono::steady_clock::time_point time;
    Snapshot counters;
};

/// Which recent interval a statistic is computed over, adapts to the rate of the statistic's events.
/// The interval is the shortest one that ends at the latest snapshot and covers at least `minimumEvents` events and `minimumSpan`.
/// If even `maximumSpan` covers fewer events, the window is that span and is marked as insufficient.
struct WindowPolicy
{
    uint64_t minimumEvents = 32;
    std::chrono::milliseconds minimumSpan{500};
    std::chrono::milliseconds maximumSpan{30000};
};

/// The counters of a window and its length.
template <typename Snapshot>
struct StatisticsWindow
{
    std::chrono::nanoseconds span{0};
    Snapshot delta;
    /// Whether the window covers `minimumEvents` events. If not, its rates are upper bounds of a low rate rather than
    /// estimates, e.g., at most `minimumEvents` per `maximumSpan`.
    bool sufficient = false;

    [[nodiscard]] double seconds() const { return std::chrono::duration<double>(span).count(); }
};

/// The window over `history`, which is ordered from the oldest snapshot to the latest, that `policy` selects.
/// None if the history holds fewer than two snapshots.
template <typename Snapshot>
std::optional<StatisticsWindow<Snapshot>> selectWindow(const std::deque<TimedSnapshot<Snapshot>>& history, const WindowPolicy& policy)
{
    if (history.size() < 2)
    {
        return std::nullopt;
    }
    const auto& latest = history.back();
    std::optional<size_t> start;
    for (size_t index = history.size() - 1; index-- > 0;)
    {
        const auto span = latest.time - history[index].time;
        if (span > policy.maximumSpan)
        {
            break;
        }
        start = index;
        if (span >= policy.minimumSpan && latest.counters.events() - history[index].counters.events() >= policy.minimumEvents)
        {
            return StatisticsWindow<Snapshot>{
                .span = latest.time - history[index].time, .delta = latest.counters - history[index].counters, .sufficient = true};
        }
    }
    /// Even the previous snapshot is older than the maximum span, e.g., after the sampler stalled: use it anyway.
    const auto& earliest = history[start.value_or(history.size() - 2)];
    return StatisticsWindow<Snapshot>{
        .span = latest.time - earliest.time, .delta = latest.counters - earliest.counters, .sufficient = false};
}

}
