# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2025-2026 Luo1imasi

add_library(utils STATIC
    close_chain_mapping.cpp
    decouple_rp1.cpp
    decouple_rpo.cpp
    motion_loader.cpp
    npz_loader.cpp
    reference_generator.cpp
)
target_include_directories(utils PUBLIC ./ ${CNPY_INCLUDE_DIR})
target_link_libraries(utils PUBLIC ${PUBLIC_DEPENDENCIES} cnpy)
