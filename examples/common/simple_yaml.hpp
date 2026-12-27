// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/BabakAkbari/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License with Citation Requirement (see LICENSE). Any public work that uses
// this code must cite: B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive
// Control," arXiv:2608.03051, 2026.
//
// Minimal YAML reader for the examples' config.yaml files.

#pragma once

#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace sim {

// Minimal zero-dependency YAML reader supporting flat key: value, inline [a, b, c],
// and block sequences (- item) as used in all example config.yaml files.
class SimpleYaml {
public:
    bool load(const std::string& path) {
        std::ifstream f(path);
        if (!f.is_open()) return false;

        std::string line;
        std::string current_list_key;
        while (std::getline(f, line)) {
            // Strip comments
            auto hash = line.find('#');
            if (hash != std::string::npos) line = line.substr(0, hash);
            std::string trimmed = trim(line);
            if (trimmed.empty()) continue;

            // Block list element: "- value"
            if (trimmed[0] == '-' && (trimmed.size() == 1 || std::isspace((unsigned char)trimmed[1]))) {
                if (!current_list_key.empty()) {
                    std::string item = trim(trimmed.substr(1));
                    if (!item.empty()) lists_[current_list_key].push_back(item);
                }
                continue;
            }

            auto colon = trimmed.find(':');
            if (colon == std::string::npos) continue;

            std::string key = trim(trimmed.substr(0, colon));
            std::string val = trim(trimmed.substr(colon + 1));
            if (val.empty()) {
                current_list_key = key;
                lists_[key].clear();
            } else {
                current_list_key.clear();
                if (val.front() == '[' && val.back() == ']') {
                    std::string inner = val.substr(1, val.size() - 2);
                    std::vector<std::string> items;
                    std::stringstream ss(inner);
                    std::string tok;
                    while (std::getline(ss, tok, ',')) {
                        std::string t = trim(tok);
                        if (!t.empty()) items.push_back(t);
                    }
                    lists_[key] = std::move(items);
                } else {
                    scalars_[key] = val;
                }
            }
        }
        return true;
    }

    bool has(const std::string& key) const {
        return scalars_.count(key) > 0 || lists_.count(key) > 0;
    }

    int get_int(const std::string& key, int def) const {
        auto it = scalars_.find(key);
        return (it != scalars_.end()) ? std::stoi(it->second) : def;
    }

    float get_float(const std::string& key, float def) const {
        auto it = scalars_.find(key);
        return (it != scalars_.end()) ? std::stof(it->second) : def;
    }

    bool get_bool(const std::string& key, bool def) const {
        auto it = scalars_.find(key);
        if (it == scalars_.end()) return def;
        std::string s = it->second;
        std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
        return (s == "true" || s == "1" || s == "yes");
    }

    std::vector<float> get_float_vec(const std::string& key, const std::vector<float>& def) const {
        auto it = lists_.find(key);
        if (it != lists_.end()) {
            std::vector<float> out;
            out.reserve(it->second.size());
            for (const auto& s : it->second) out.push_back(std::stof(s));
            return out;
        }
        auto sit = scalars_.find(key);
        if (sit != scalars_.end()) {
            return std::vector<float>(def.size() ? def.size() : 1, std::stof(sit->second));
        }
        return def;
    }

    std::vector<float> get_float_vec_sized(const std::string& key, int n, float def_val) const {
        auto it = lists_.find(key);
        if (it != lists_.end()) {
            std::vector<float> out;
            out.reserve(it->second.size());
            for (const auto& s : it->second) out.push_back(std::stof(s));
            return out;
        }
        auto sit = scalars_.find(key);
        if (sit != scalars_.end()) {
            return std::vector<float>(n, std::stof(sit->second));
        }
        return std::vector<float>(n, def_val);
    }

private:
    static std::string trim(const std::string& s) {
        size_t a = 0;
        while (a < s.size() && std::isspace((unsigned char)s[a])) ++a;
        size_t b = s.size();
        while (b > a && std::isspace((unsigned char)s[b - 1])) --b;
        return s.substr(a, b - a);
    }

    std::unordered_map<std::string, std::string> scalars_;
    std::unordered_map<std::string, std::vector<std::string>> lists_;
};

} // namespace sim

