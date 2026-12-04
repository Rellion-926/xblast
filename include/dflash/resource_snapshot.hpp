#pragma once

#include <cstdlib>
#include <chrono>
#include <dirent.h>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <string>

namespace dflash {

inline uint64_t resourceTimeMs() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline void resourceSnapshot(const char* stage) {
  if (!std::getenv("XBLAST_RESOURCE_MEMORY")) return;
  std::ostringstream output;
  output << "[resource-memory] stage=" << stage << " mono_ms=" << resourceTimeMs();
  auto fields = [&](const char* path, const std::set<std::string>& names) {
    std::ifstream source(path);
    std::string line;
    while (std::getline(source, line)) {
      const auto separator = line.find(':');
      const auto key = line.substr(0, separator);
      if (separator == std::string::npos || !names.count(key)) continue;
      std::istringstream value(line.substr(separator + 1));
      uint64_t number = 0;
      if (value >> number) output << ' ' << key << "_kib=" << number;
    }
  };
  fields("/proc/meminfo", {"MemAvailable", "MemFree", "DMA-BufUsed", "DMA-BufCache"});
  fields("/proc/self/status", {"VmRSS", "VmHWM", "RssAnon", "VmSwap"});
  fields("/proc/self/smaps_rollup", {"Pss"});
  std::set<std::string> inodes;
  uint64_t total = 0;
  if (DIR* directory = opendir("/proc/self/fdinfo")) {
    while (const auto* entry = readdir(directory)) {
      if (entry->d_name[0] == '.') continue;
      std::ifstream source(std::string("/proc/self/fdinfo/") + entry->d_name);
      std::string line, inode;
      uint64_t size = 0;
      bool dma = false;
      while (std::getline(source, line)) {
        std::istringstream value(line);
        std::string key;
        value >> key;
        if (key == "exp_name:") dma = true;
        else if (key == "size:") value >> size;
        else if (key == "ino:") value >> inode;
      }
      if (dma && !inode.empty() && inodes.insert(inode).second) total += size;
    }
    closedir(directory);
  }
  output << " dma_fd_count=" << inodes.size() << " dma_fd_bytes=" << total << '\n';
  std::cout << output.str();
}

}
