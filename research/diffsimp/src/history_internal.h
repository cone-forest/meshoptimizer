// SPDX-License-Identifier: MIT
// Internal history layout for forward/backward (not a public API).

#pragma once

#include "diffsimp.h"

#include <vector>

struct diffsimp_Round
{
	std::vector<diffsimp_Collapse> collapses;
};

struct diffsimp_Pass
{
	std::vector<float> input_positions; // tight xyz, length 3 * vertex_count
	std::vector<unsigned int> input_indices;
	float mean_area = 0.f;
	std::vector<diffsimp_Round> rounds;
	std::vector<unsigned int> end_indices;
};

struct diffsimp_History
{
	std::vector<unsigned int> original_indices;
	std::vector<float> original_positions;
	size_t vertex_count = 0;
	size_t stride_bytes = 0;
	float eta = kDiffsimpEta;
	std::vector<unsigned char> vertex_lock;
	std::vector<unsigned int> final_indices;
	std::vector<diffsimp_Pass> passes;

	// Optional compact active-vertex representation populated by clodDiffsimpSimplify
	// so GPU backward and chain replay only process vertices touched by this group.
	std::vector<unsigned int> compact_l2g;
	std::vector<unsigned int> compact_original_indices;
	std::vector<unsigned char> compact_vertex_lock;
	std::vector<diffsimp_Pass> compact_passes;
};

void diffsimp_historyRecordInput(
    diffsimp_History* history,
    const unsigned int* indices,
    size_t index_count,
    const float* positions,
    size_t vertex_count,
    size_t stride_bytes,
    const unsigned char* vertex_lock,
    float eta);

void diffsimp_historyBeginPass(
    diffsimp_History* history,
    const unsigned int* indices,
    size_t index_count,
    const float* positions,
    size_t vertex_count,
    size_t stride_bytes,
    float mean_area);

diffsimp_Round* diffsimp_historyBeginRound(diffsimp_History* history);

void diffsimp_historyEndPass(diffsimp_History* history, const unsigned int* indices, size_t index_count);

void diffsimp_historyRecordFinal(
    diffsimp_History* history,
    const unsigned int* indices,
    size_t index_count);