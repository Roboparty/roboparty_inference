// SPDX-License-Identifier: GPL-3.0
// Copyright (C) 2025-2026 Luo1imasi

#pragma once

#include <cnpy.h>
#include <map>
#include <string>
#include <vector>

// cnpy retains the width but drops the dtype (e.g. f4 vs i4).
struct NpzArray : cnpy::NpyArray {
    std::string dtype;
};
using NpzArrays = std::map<std::string, NpzArray>;

// Loads only the named arrays; missing names are absent from the result.
NpzArrays load_npz(const std::string& path, const std::vector<std::string>& names);
NpzArray load_npz(const std::string& path, const std::string& name);
