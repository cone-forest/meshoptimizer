#include "clusterlod_diffsimp.h"

#include <cstring>
#include <vector>

#ifdef DIFFSIMP_CUDA
#include <cuda_runtime.h>
#endif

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
	int devices = 0;
	if (cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0)
		return diffsimp_simplifyCuda(destination, positions_out, history, mesh, config);
#endif
	return diffsimp_simplify(destination, positions_out, history, mesh, config);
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

	std::vector<unsigned char> seen(vertex_count, 0);
	size_t unique = 0;
	size_t n_locked = 0;
	for (size_t i = 0; i < index_count; ++i)
	{
		unsigned int v = indices[i];
		if (v >= vertex_count || seen[v])
			continue;
		seen[v] = 1;
		unique++;
		if (vertex_lock && (vertex_lock[v] & 1))
			n_locked++;
	}

	// clusterlod's lock vector covers the whole mesh. DiffSimp treats every locked
	// vertex as part of this mesh, so drop lock bits on vertices this group never
	// references. In-group border locks stay set.
	std::vector<unsigned char> group_locks;
	const unsigned char* locks = vertex_lock;
	if (vertex_lock)
	{
		group_locks.assign(vertex_lock, vertex_lock + vertex_count);
		for (size_t v = 0; v < vertex_count; ++v)
			if (!seen[v])
				group_locks[v] = 0;
		locks = group_locks.empty() ? NULL : &group_locks[0];
	}

	// K = max(locked count, unique * index ratio), never below the locked count.
	size_t proportional = 0;
	if (index_count > 0)
		proportional = (unique * target_index_count + index_count / 2) / index_count;
	size_t target_vertices = proportional > n_locked ? proportional : n_locked;

	diffsimp_Config config = diffsimp_defaultConfig(target_vertices);
	config.target_index_count = target_index_count;
	config.snap_to_survivor = ctx ? ctx->snap_to_survivor : 0;

	// Own the output so an early return inside DiffSimp cannot clobber the working buffer.
	std::vector<float> positions_out(vertex_count * stride_floats);
	for (size_t v = 0; v < vertex_count; ++v)
	{
		positions_out[v * stride_floats + 0] = vertex_positions[v * stride_floats + 0];
		positions_out[v * stride_floats + 1] = vertex_positions[v * stride_floats + 1];
		positions_out[v * stride_floats + 2] = vertex_positions[v * stride_floats + 2];
	}

	diffsimp_Mesh mesh = {};
	mesh.indices = indices;
	mesh.index_count = index_count;
	mesh.vertex_positions = vertex_positions;
	mesh.vertex_count = vertex_count;
	mesh.vertex_positions_stride = vertex_positions_stride;
	mesh.vertex_lock = locks;

	diffsimp_History* history = diffsimp_historyCreate();
	size_t n = simplifyDispatch(destination, positions_out.data(), history, &mesh, &config);

	for (size_t v = 0; v < vertex_count; ++v)
	{
		vertex_positions[v * stride_floats + 0] = positions_out[v * stride_floats + 0];
		vertex_positions[v * stride_floats + 1] = positions_out[v * stride_floats + 1];
		vertex_positions[v * stride_floats + 2] = positions_out[v * stride_floats + 2];
	}

	if (ctx && ctx->group_histories)
		ctx->group_histories->push_back(history);
	else
		diffsimp_historyDestroy(history);

	return n;
}
