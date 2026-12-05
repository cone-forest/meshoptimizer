// SPDX-License-Identifier: MIT

#include "diffsimp.h"
#include "history_internal.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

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

namespace
{

static const char kHistoryMagic[8] = {'D', 'S', 'H', 'I', 'S', 'T', '0', '1'};
static const uint32_t kHistoryVersion = 2;

static bool writeU32(FILE* f, uint32_t v)
{
	return std::fwrite(&v, sizeof(v), 1, f) == 1;
}

static bool readU32(FILE* f, uint32_t* v)
{
	return std::fread(v, sizeof(*v), 1, f) == 1;
}

static bool writeF32Array(FILE* f, const float* data, size_t count)
{
	return count == 0 || std::fwrite(data, sizeof(float), count, f) == count;
}

static bool readF32Array(FILE* f, std::vector<float>& out, size_t count)
{
	out.resize(count);
	if (count == 0)
		return true;
	return std::fread(out.data(), sizeof(float), count, f) == count;
}

static bool writeU32Array(FILE* f, const std::vector<unsigned int>& data)
{
	return data.empty() || std::fwrite(data.data(), sizeof(unsigned int), data.size(), f) == data.size();
}

static bool readU32Array(FILE* f, std::vector<unsigned int>& out, size_t count)
{
	out.resize(count);
	if (count == 0)
		return true;
	return std::fread(out.data(), sizeof(unsigned int), count, f) == count;
}

static bool writeCollapse(FILE* f, const diffsimp_Collapse& col)
{
	if (!writeU32(f, col.i) || !writeU32(f, col.j) || !writeU32(f, col.survivor) || !writeU32(f, col.removed))
		return false;
	const unsigned char bytes[4] = {col.placement, col.clamp, col.k_e, 0};
	return std::fwrite(bytes, 1, 4, f) == 4;
}

static bool readCollapse(FILE* f, diffsimp_Collapse& col)
{
	if (!readU32(f, &col.i) || !readU32(f, &col.j) || !readU32(f, &col.survivor) || !readU32(f, &col.removed))
		return false;
	unsigned char bytes[4];
	if (std::fread(bytes, 1, 4, f) != 4)
		return false;
	col.placement = bytes[0];
	col.clamp = bytes[1];
	col.k_e = bytes[2];
	return true;
}

} // namespace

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
    const unsigned char* vertex_lock,
    float eta)
{
	if (history == nullptr)
		return;

	history->original_indices.assign(indices, indices + index_count);
	copyTightPositions(&history->original_positions, positions, vertex_count, stride_bytes);
	history->vertex_count = vertex_count;
	history->stride_bytes = stride_bytes;
	history->eta = eta;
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
	if (history == nullptr || path == nullptr || history->vertex_count == 0)
		return -1;

	FILE* f = std::fopen(path, "wb");
	if (!f)
		return -1;

	const uint32_t vertex_count = static_cast<uint32_t>(history->vertex_count);
	const uint32_t index_count0 = static_cast<uint32_t>(history->original_indices.size());
	const uint32_t pass_count = static_cast<uint32_t>(history->passes.size());
	const float eta = history->eta;

	bool ok = std::fwrite(kHistoryMagic, 1, 8, f) == 8 && writeU32(f, kHistoryVersion) &&
	          writeU32(f, vertex_count) && writeU32(f, index_count0) && writeU32(f, pass_count) &&
	          std::fwrite(&eta, sizeof(eta), 1, f) == 1 &&
	          writeF32Array(f, history->original_positions.data(), history->original_positions.size()) &&
	          writeU32Array(f, history->original_indices);

	if (ok)
	{
		for (uint32_t v = 0; v < vertex_count; ++v)
		{
			const unsigned char lock =
			    (v < history->vertex_lock.size() && history->vertex_lock[v]) ? 1u : 0u;
			ok = std::fwrite(&lock, 1, 1, f) == 1;
			if (!ok)
				break;
		}
	}

	for (uint32_t p = 0; ok && p < pass_count; ++p)
	{
		const diffsimp_Pass& pass = history->passes[p];
		const uint32_t pass_index_count = static_cast<uint32_t>(pass.input_indices.size());
		const uint32_t round_count = static_cast<uint32_t>(pass.rounds.size());

		ok = writeU32(f, pass_index_count) &&
		     writeF32Array(f, pass.input_positions.data(), pass.input_positions.size()) &&
		     writeU32Array(f, pass.input_indices);

		float mean_area = pass.mean_area;
		ok = ok && std::fwrite(&mean_area, sizeof(mean_area), 1, f) == 1 && writeU32(f, round_count);

		for (uint32_t r = 0; ok && r < round_count; ++r)
		{
			const diffsimp_Round& round = pass.rounds[r];
			const uint32_t collapse_count = static_cast<uint32_t>(round.collapses.size());
			ok = writeU32(f, collapse_count);
			for (uint32_t c = 0; ok && c < collapse_count; ++c)
				ok = writeCollapse(f, round.collapses[c]);
		}
	}

	std::fclose(f);
	return ok ? 0 : -1;
}

diffsimp_History* diffsimp_historyLoad(const char* path)
{
	if (path == nullptr)
		return nullptr;

	FILE* f = std::fopen(path, "rb");
	if (!f)
		return nullptr;

	char magic[8];
	uint32_t version = 0;
	uint32_t vertex_count = 0;
	uint32_t index_count0 = 0;
	uint32_t pass_count = 0;

	bool ok = std::fread(magic, 1, 8, f) == 8 && std::memcmp(magic, kHistoryMagic, 8) == 0 &&
	          readU32(f, &version) && (version == 1 || version == kHistoryVersion) &&
	          readU32(f, &vertex_count) && readU32(f, &index_count0) && readU32(f, &pass_count);

	diffsimp_History* history = ok ? new diffsimp_History() : nullptr;
	if (!history)
	{
		std::fclose(f);
		return nullptr;
	}

	if (version >= 2)
		ok = ok && std::fread(&history->eta, sizeof(history->eta), 1, f) == 1;
	else
		history->eta = kDiffsimpEta;

	ok = ok && readF32Array(f, history->original_positions, vertex_count * 3) &&
	     readU32Array(f, history->original_indices, index_count0);

	history->vertex_count = vertex_count;
	history->stride_bytes = sizeof(float) * 3;
	history->vertex_lock.resize(vertex_count);

	for (uint32_t v = 0; ok && v < vertex_count; ++v)
	{
		unsigned char lock = 0;
		ok = std::fread(&lock, 1, 1, f) == 1;
		history->vertex_lock[v] = lock;
	}

	for (uint32_t p = 0; ok && p < pass_count; ++p)
	{
		diffsimp_Pass pass = {};
		uint32_t pass_index_count = 0;
		uint32_t round_count = 0;

		ok = readU32(f, &pass_index_count) &&
		     readF32Array(f, pass.input_positions, vertex_count * 3) &&
		     readU32Array(f, pass.input_indices, pass_index_count) &&
		     (std::fread(&pass.mean_area, sizeof(pass.mean_area), 1, f) == 1) && readU32(f, &round_count);

		for (uint32_t r = 0; ok && r < round_count; ++r)
		{
			diffsimp_Round round;
			uint32_t collapse_count = 0;
			ok = readU32(f, &collapse_count);
			round.collapses.resize(collapse_count);
			for (uint32_t c = 0; ok && c < collapse_count; ++c)
				ok = readCollapse(f, round.collapses[c]);
			pass.rounds.push_back(std::move(round));
		}

		history->passes.push_back(std::move(pass));
	}

	std::fclose(f);
	if (!ok)
	{
		delete history;
		return nullptr;
	}
	return history;
}