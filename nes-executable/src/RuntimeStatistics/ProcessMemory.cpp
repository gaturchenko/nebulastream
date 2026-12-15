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

#include <RuntimeStatistics/ProcessMemory.hpp>

#include <cstdint>
#include <fstream>
#include <unistd.h>

namespace NES
{

int64_t residentMemoryBytes()
{
    std::ifstream statm("/proc/self/statm");
    int64_t sizePages = 0;
    int64_t residentPages = 0;
    if (!(statm >> sizePages >> residentPages))
    {
        return -1;
    }
    return residentPages * static_cast<int64_t>(sysconf(_SC_PAGESIZE));
}

}
