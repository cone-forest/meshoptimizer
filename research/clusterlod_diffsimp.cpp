#include "clusterlod_diffsimp.h"

#include "diffsimp/src/history_internal.h"

#include <algorithm>
#include <cstring>
#include <vector>

namespace
{

static size_t simplifyDispatch(
    unsigned int* destination,
    float* positions_out,
    diffsimp_History* history,
    const diffsimp_Mesh* mesh,
    const diffsimp_Config* config)
{
#ifdef DIFFSIMP_CUDA
	if (diffsimp_cudaAvailable())
		return diffsimp_simplifyCuda(destination, positions_out, history, mesh, config);
#endif
	return diffsimp_simplify(destination, positions_out, history, mesh, config);
}

struct ClodDiffsimpScratch
{
	std::vector<unsigned int> g2l;
	std::vector<unsigned int> l2g;
	std::vector<unsigned int> local_indices;
	std::vector<float> local_pos_in;
	std::vector<float> local_pos_out;
	std::vector<unsigned char> local_locks;
	std::vector<unsigned int> local_dest;
};

static ClodDiffsimpScratch& getScratch()
{
	thread_local ClodDiffsimpScratch scratch;
	return scratch;
}

} // namespace

void clodUseDiffsimp(clodConfig* config, clodDiffsimpContext* ctx)
{
	config->simplify = clodDiffsimpSimplify;
	config->simplify_context = ctx;
}

size_t clodDiffsimpSimplify(void* simplify_context, unsigned int* destination, const unsigned int* indices, size_t index_count, float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, const unsigned char* vertex_lock, size_t target_index_count, float* result_error)
{
	clodDiffsimpContext* ctx = (clodDiffsimpContext*)simplify_context;

	if (result_error)
		*result_error = 0.f;

	if (!destination || !indices || !vertex_positions || vertex_count == 0 || index_count == 0)
		return 0;

	const size_t stride_floats = vertex_positions_stride / sizeof(float);
	if (stride_floats < 3)
		return 0;

	ClodDiffsimpScratch& s = getScratch();
	if (s.g2l.size() < vertex_count)
		s.g2l.assign(vertex_count, 0xffffffffu);

	s.l2g.clear();
	for (size_t i = 0; i < index_count; ++i)
	{
		unsigned int v = indices[i];
		if (v < vertex_count && s.g2l[v] == 0xffffffffu)
		{
			s.g2l[v] = 0u;
			s.l2g.push_back(v);
		}
	}

	// Sort local-to-global IDs in ascending global order so every edge ordering
	// and tie-break in DiffSimp matches running on the uncompacted global mesh.
	std::sort(s.l2g.begin(), s.l2g.end());
	const size_t local_n = s.l2g.size();
	for (size_t lv = 0; lv < local_n; ++lv)
		s.g2l[s.l2g[lv]] = (unsigned int)lv;

	s.local_indices.resize(index_count);
	for (size_t i = 0; i < index_count; ++i)
	{
		unsigned int v = indices[i];
		s.local_indices[i] = v < vertex_count ? s.g2l[v] : (unsigned int)local_n;
	}

	s.local_pos_in.resize(local_n * 3);
	s.local_pos_out.resize(local_n * 3);
	for (size_t lv = 0; lv < local_n; ++lv)
	{
		const unsigned int gv = s.l2g[lv];
		const float* src = vertex_positions + gv * stride_floats;
		s.local_pos_in[lv * 3 + 0] = src[0];
		s.local_pos_in[lv * 3 + 1] = src[1];
		s.local_pos_in[lv * 3 + 2] = src[2];
	}
	std::memcpy(s.local_pos_out.data(), s.local_pos_in.data(), local_n * 3 * sizeof(float));

	if (vertex_lock)
	{
		s.local_locks.resize(local_n);
		for (size_t lv = 0; lv < local_n; ++lv)
			s.local_locks[lv] = vertex_lock[s.l2g[lv]];
	}

	// clusterlod specifies an index budget only; leave target_vertex_count at 0
	// so DiffSimp stops as soon as target_index_count is reached.
	diffsimp_Config config = diffsimp_defaultConfig(0);
	config.target_index_count = target_index_count;
	config.snap_to_survivor = ctx ? ctx->snap_to_survivor : 0;

	diffsimp_Mesh local_mesh = {};
	local_mesh.indices = s.local_indices.data();
	local_mesh.index_count = index_count;
	local_mesh.vertex_positions = s.local_pos_in.data();
	local_mesh.vertex_count = local_n;
	local_mesh.vertex_positions_stride = sizeof(float) * 3;
	local_mesh.vertex_lock = vertex_lock ? s.local_locks.data() : NULL;

	const bool record_history = (ctx != NULL && ctx->group_histories != NULL);
	diffsimp_History* local_history = record_history ? diffsimp_historyCreate() : NULL;

	s.local_dest.resize(index_count);
	size_t n = simplifyDispatch(s.local_dest.data(), s.local_pos_out.data(), local_history, &local_mesh, &config);

	for (size_t i = 0; i < n; ++i)
	{
		unsigned int lv = s.local_dest[i];
		destination[i] = lv < local_n ? s.l2g[lv] : (unsigned int)vertex_count;
	}

	for (size_t lv = 0; lv < local_n; ++lv)
	{
		const unsigned int gv = s.l2g[lv];
		float* dst = vertex_positions + gv * stride_floats;
		dst[0] = s.local_pos_out[lv * 3 + 0];
		dst[1] = s.local_pos_out[lv * 3 + 1];
		dst[2] = s.local_pos_out[lv * 3 + 2];
	}

	if (record_history)
	{
		diffsimp_History* history = diffsimp_historyCreate();
		history->original_indices.assign(indices, indices + index_count);
		history->original_positions.resize(vertex_count * 3);
		for (size_t v = 0; v < vertex_count; ++v)
		{
			const float* src = vertex_positions + v * stride_floats;
			history->original_positions[v * 3 + 0] = src[0];
			history->original_positions[v * 3 + 1] = src[1];
			history->original_positions[v * 3 + 2] = src[2];
		}
		// Restore pre-hook positions for the touched vertices in original_positions.
		for (size_t lv = 0; lv < local_n; ++lv)
		{
			const unsigned int gv = s.l2g[lv];
			history->original_positions[gv * 3 + 0] = s.local_pos_in[lv * 3 + 0];
			history->original_positions[gv * 3 + 1] = s.local_pos_in[lv * 3 + 1];
			history->original_positions[gv * 3 + 2] = s.local_pos_in[lv * 3 + 2];
		}

		history->vertex_count = vertex_count;
		history->stride_bytes = vertex_positions_stride;
		history->eta = local_history->eta;
		if (vertex_lock)
		{
			history->vertex_lock.assign(vertex_count, 0);
			for (size_t lv = 0; lv < local_n; ++lv)
				history->vertex_lock[s.l2g[lv]] = s.local_locks[lv];
		}
		history->final_indices.assign(destination, destination + n);

		history->passes.reserve(local_history->passes.size());
		for (size_t p = 0; p < local_history->passes.size(); ++p)
		{
			const diffsimp_Pass& lp = local_history->passes[p];
			diffsimp_Pass gp = {};
			gp.mean_area = lp.mean_area;
			gp.input_positions = history->original_positions;
			for (size_t lv = 0; lv < local_n; ++lv)
			{
				const unsigned int gv = s.l2g[lv];
				gp.input_positions[gv * 3 + 0] = lp.input_positions[lv * 3 + 0];
				gp.input_positions[gv * 3 + 1] = lp.input_positions[lv * 3 + 1];
				gp.input_positions[gv * 3 + 2] = lp.input_positions[lv * 3 + 2];
			}
			gp.input_indices.resize(lp.input_indices.size());
			for (size_t i = 0; i < lp.input_indices.size(); ++i)
			{
				unsigned int lv = lp.input_indices[i];
				gp.input_indices[i] = lv < local_n ? s.l2g[lv] : (unsigned int)vertex_count;
			}
			gp.end_indices.resize(lp.end_indices.size());
			for (size_t i = 0; i < lp.end_indices.size(); ++i)
			{
				unsigned int lv = lp.end_indices[i];
				gp.end_indices[i] = lv < local_n ? s.l2g[lv] : (unsigned int)vertex_count;
			}
			gp.rounds.resize(lp.rounds.size());
			for (size_t r = 0; r < lp.rounds.size(); ++r)
			{
				const diffsimp_Round& lr = lp.rounds[r];
				diffsimp_Round& gr = gp.rounds[r];
				gr.collapses.resize(lr.collapses.size());
				for (size_t c = 0; c < lr.collapses.size(); ++c)
				{
					diffsimp_Collapse col = lr.collapses[c];
					col.i = col.i < local_n ? s.l2g[col.i] : (unsigned int)vertex_count;
					col.j = col.j < local_n ? s.l2g[col.j] : (unsigned int)vertex_count;
					col.survivor = col.survivor < local_n ? s.l2g[col.survivor] : (unsigned int)vertex_count;
					col.removed = col.removed < local_n ? s.l2g[col.removed] : (unsigned int)vertex_count;
					gr.collapses[c] = col;
				}
			}
			history->passes.push_back(std::move(gp));
		}

		history->compact_l2g = s.l2g;
		history->compact_original_indices = std::move(local_history->original_indices);
		history->compact_vertex_lock = std::move(local_history->vertex_lock);
		history->compact_passes = std::move(local_history->passes);
		diffsimp_historyDestroy(local_history);

		ctx->group_histories->push_back(history);
	}

	// Reset only the entries we touched so the lookup stays O(local_n).
	for (size_t lv = 0; lv < local_n; ++lv)
		s.g2l[s.l2g[lv]] = 0xffffffffu;

	return n;
}
