// SPDX-License-Identifier: MIT

#include "diffsimp.h"
#include "history_internal.h"

#include <cstring>

static void copyTightPositions(
    std::vector<float>* out,
    const float* positions,
    size_t vertex_count,
    size_t stride_bytes)
{
	out->resize(vertex_count * 3);
	for (size_t v = 0; v < vertex_count; ++v)
	{
		const float* p =
		    reinterpret_cast<const float*>(reinterpret_cast<const unsigned char*>(positions) + stride_bytes * v);
		(*out)[v * 3 + 0] = p[0];
		(*out)[v * 3 + 1] = p[1];
		(*out)[v * 3 + 2] = p[2];
	}
}

diffsimp_History* diffsimp_historyCreate(void)
{
	return new diffsimp_History();
}

void diffsimp_historyDestroy(diffsimp_History* history)
{
	delete history;
}

void diffsimp_historyClear(diffsimp_History* history)
{
	if (history == nullptr)
	{
		return;
	}
	*history = diffsimp_History();
}

size_t diffsimp_historyPassCount(const diffsimp_History* history)
{
	if (history == nullptr)
	{
		return 0;
	}
	return history->passes.size();
}

size_t diffsimp_historyCollapseCount(const diffsimp_History* history)
{
	if (history == nullptr)
	{
		return 0;
	}
	size_t count = 0;
	for (const diffsimp_Pass& pass : history->passes)
	{
		for (const diffsimp_Round& round : pass.rounds)
			count += round.collapses.size();
	}
	return count;
}

void diffsimp_historyRecordInput(
    diffsimp_History* history,
    const unsigned int* indices,
    size_t index_count,
    const float* positions,
    size_t vertex_count,
    size_t stride_bytes,
    const unsigned char* vertex_lock)
{
	if (history == nullptr)
		return;

	history->original_indices.assign(indices, indices + index_count);
	copyTightPositions(&history->original_positions, positions, vertex_count, stride_bytes);
	history->vertex_count = vertex_count;
	history->stride_bytes = stride_bytes;
	history->vertex_lock.clear();
	if (vertex_lock)
	{
		history->vertex_lock.assign(vertex_lock, vertex_lock + vertex_count);
	}
}

void diffsimp_historyBeginPass(
    diffsimp_History* history,
    const unsigned int* indices,
    size_t index_count,
    const float* positions,
    size_t vertex_count,
    size_t stride_bytes,
    float mean_area)
{
	if (history == nullptr)
		return;

	diffsimp_Pass pass = {};
	copyTightPositions(&pass.input_positions, positions, vertex_count, stride_bytes);
	pass.input_indices.assign(indices, indices + index_count);
	pass.mean_area = mean_area;
	history->passes.push_back(std::move(pass));
}

diffsimp_Round* diffsimp_historyBeginRound(diffsimp_History* history)
{
	if (history == nullptr || history->passes.empty())
		return nullptr;
	diffsimp_Pass& pass = history->passes.back();
	pass.rounds.push_back(diffsimp_Round());
	return &pass.rounds.back();
}

void diffsimp_historyEndPass(diffsimp_History* history, const unsigned int* indices, size_t index_count)
{
	if (history == nullptr || history->passes.empty())
		return;
	diffsimp_Pass& pass = history->passes.back();
	pass.end_indices.assign(indices, indices + index_count);
}

void diffsimp_historyRecordFinal(diffsimp_History* history, const unsigned int* indices, size_t index_count)
{
	if (history == nullptr)
		return;
	history->final_indices.assign(indices, indices + index_count);
}

int diffsimp_historySave(const diffsimp_History* history, const char* path)
{
	(void)history;
	(void)path;
	return -1;
}

diffsimp_History* diffsimp_historyLoad(const char* path)
{
	(void)path;
	return nullptr;
}