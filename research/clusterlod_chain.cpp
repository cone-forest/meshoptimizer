#include "clusterlod_chain.h"

#include "diffsimp/src/history_internal.h"

#include <cstring>
#include <float.h>
#include <vector>

void clodChainBindHistories(
    clodGroupRecord* records,
    const int* depths,
    const float* errors,
    size_t emitted_count,
    diffsimp_History* const* histories,
    size_t history_count,
    size_t vertex_count)
{
	if (!records)
		return;

	for (size_t i = 0; i < emitted_count; ++i)
	{
		clodGroupRecord rec = {};
		rec.depth = depths ? depths[i] : 0;
		rec.group_id = (int)i;
		rec.vertex_count = vertex_count;
		rec.history = NULL;
		// Same index as the hook call. Do not compact past terminal attempts:
		// those still occupy group_histories[i] and belong to emitted group i.
		const bool terminal = errors && errors[i] == FLT_MAX;
		if (!terminal && histories && i < history_count)
			rec.history = histories[i];
		records[i] = rec;
	}
}

void clodChainBackward(
    float* g_input,
    const float* g_cut,
    const clodGroupRecord* groups,
    size_t group_count,
    const diffsimp_Mesh* original_mesh)
{
	if (!g_input || !original_mesh)
		return;

	const size_t n = original_mesh->vertex_count;
	if (n == 0)
		return;

	std::vector<float> g(n * 3, 0.f);
	if (g_cut)
		std::memcpy(g.data(), g_cut, n * 3 * sizeof(float));

	// Emission order is depth-major. Walking it backwards is coarse to fine,
	// and within one depth it undoes the hook calls from last to first.
	if (groups)
	{
		for (size_t step = group_count; step-- > 0;)
		{
			const diffsimp_History* history = groups[step].history;
			if (!history)
				continue;

			std::vector<float> packed;
			const float* pos = NULL;
			size_t stride = sizeof(float) * 3;
			if (history->original_positions.size() == n * 3)
				pos = history->original_positions.data();
			else if (original_mesh->vertex_positions && original_mesh->vertex_positions_stride >= sizeof(float) * 3)
			{
				stride = original_mesh->vertex_positions_stride;
				if (stride == sizeof(float) * 3)
					pos = original_mesh->vertex_positions;
				else
				{
					packed.resize(n * 3);
					for (size_t v = 0; v < n; ++v)
					{
						const float* src = reinterpret_cast<const float*>(
						    reinterpret_cast<const unsigned char*>(original_mesh->vertex_positions) + stride * v);
						packed[3 * v + 0] = src[0];
						packed[3 * v + 1] = src[1];
						packed[3 * v + 2] = src[2];
					}
					pos = packed.data();
					stride = sizeof(float) * 3;
				}
			}
			else
				continue;

			diffsimp_Mesh mesh = {};
			mesh.vertex_positions = pos;
			mesh.vertex_count = n;
			mesh.vertex_positions_stride = stride;
			if (!history->original_indices.empty())
			{
				mesh.indices = history->original_indices.data();
				mesh.index_count = history->original_indices.size();
			}
			else
			{
				mesh.indices = original_mesh->indices;
				mesh.index_count = original_mesh->index_count;
			}
			if (!history->vertex_lock.empty())
				mesh.vertex_lock = history->vertex_lock.data();

			std::vector<float> g_in(n * 3);
			diffsimp_backwardCpu(g_in.data(), g.data(), history, &mesh);
			g.swap(g_in);
		}
	}

	std::memcpy(g_input, g.data(), n * 3 * sizeof(float));
}
