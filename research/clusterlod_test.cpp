#define CLUSTERLOD_IMPLEMENTATION
#include "meshoptimizer.h"
#include "clusterlod.h"

#include <assert.h>
#include <float.h>
#include <stdio.h>
#include <vector>
#include <string.h>
#include <map>

struct ClusterRecord
{
	bool had_positions;
	std::vector<float> positions;
	size_t vertex_count;
	size_t positions_stride;
};

struct Bake
{
	std::vector<unsigned int> indices;
	std::vector<int> groups; // group id per cluster block
	std::vector<float> errors;
	std::vector<std::vector<ClusterRecord>> cluster_records;
	size_t mesh_vertex_count;
	int next_id;
};

static int recordGroup(void* ctx, clodGroup group, const clodCluster* clusters, size_t cluster_count)
{
	Bake* bake = (Bake*)ctx;
	int id = bake->next_id++;
	bake->errors.push_back(group.simplified.error);
	std::vector<ClusterRecord> group_records;
	for (size_t i = 0; i < cluster_count; ++i)
	{
		bake->indices.insert(bake->indices.end(), clusters[i].indices, clusters[i].indices + clusters[i].index_count);
		bake->indices.push_back(0xFFFFFFFFu); // cluster separator
		ClusterRecord rec = {};
		rec.had_positions = clusters[i].vertex_positions != NULL;
		rec.vertex_count = clusters[i].vertex_count;
		rec.positions_stride = clusters[i].vertex_positions_stride;
		if (rec.had_positions)
		{
			size_t stride_floats = clusters[i].vertex_positions_stride / sizeof(float);
			rec.positions.assign(clusters[i].vertex_positions,
			    clusters[i].vertex_positions + bake->mesh_vertex_count * stride_floats);
		}
		group_records.push_back(rec);
	}
	bake->groups.push_back(int(cluster_count));
	bake->cluster_records.push_back(group_records);
	return id;
}

static void makeTwoQuadMesh(std::vector<unsigned int>& idx, std::vector<float>& pos)
{
	// A mildly refined grid so clusterlod produces more than one group.
	pos.clear();
	idx.clear();
	const int N = 8;
	for (int y = 0; y <= N; ++y)
		for (int x = 0; x <= N; ++x)
		{
			pos.push_back(float(x));
			pos.push_back(float(y));
			pos.push_back(0.f);
		}
	for (int y = 0; y < N; ++y)
		for (int x = 0; x < N; ++x)
		{
			unsigned int a = unsigned(y * (N + 1) + x);
			unsigned int b = a + 1;
			unsigned int c = a + unsigned(N + 1);
			unsigned int d = c + 1;
			idx.push_back(a); idx.push_back(b); idx.push_back(d);
			idx.push_back(a); idx.push_back(d); idx.push_back(c);
		}
}

static clodMesh makeMesh(const std::vector<unsigned int>& idx, const std::vector<float>& pos)
{
	clodMesh mesh = {};
	mesh.indices = idx.data();
	mesh.index_count = idx.size();
	mesh.vertex_count = pos.size() / 3;
	mesh.vertex_positions = pos.data();
	mesh.vertex_positions_stride = 12;
	return mesh;
}

static Bake runBake(clodConfig config, const clodMesh& mesh)
{
	Bake bake = {};
	bake.mesh_vertex_count = mesh.vertex_count;
	clodBuild(config, mesh, &bake, recordGroup);
	return bake;
}

struct PassCtx
{
	clodConfig base;
};

static size_t passthroughSimplify(void* simplify_context, unsigned int* destination, const unsigned int* indices, size_t index_count, float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, const unsigned char* vertex_lock, size_t target_index_count, float* result_error)
{
	(void)vertex_positions;
	PassCtx* ctx = (PassCtx*)simplify_context;
	unsigned int options = meshopt_SimplifySparse | meshopt_SimplifyErrorAbsolute;
	if (ctx->base.simplify_error_clamped)
		options |= meshopt_SimplifyErrorClamped;
	if (ctx->base.simplify_permissive)
		options |= meshopt_SimplifyPermissive;
	if (ctx->base.simplify_regularize)
		options |= meshopt_SimplifyRegularize;
	if (ctx->base.simplify_preserve_folds)
		options |= meshopt_SimplifyPreserveFolds;
	std::vector<unsigned int> dest(index_count);
	size_t n = meshopt_simplifyWithAttributes(dest.data(), indices, index_count,
	    vertex_positions, vertex_count, vertex_positions_stride,
	    /*attributes*/ 0, 0, 0, 0,
	    vertex_lock, target_index_count, FLT_MAX, options, result_error);
	memcpy(destination, dest.data(), n * sizeof(unsigned int));
	return n;
}

static size_t liftInterior(void* simplify_context, unsigned int* destination, const unsigned int* indices, size_t index_count, float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, const unsigned char* vertex_lock, size_t target_index_count, float* result_error)
{
	(void)simplify_context;
	(void)target_index_count;
	memcpy(destination, indices, index_count * sizeof(unsigned int));
	size_t stride = vertex_positions_stride / sizeof(float);
	(void)vertex_count;
	for (size_t i = 0; i < index_count; ++i)
	{
		unsigned int v = indices[i];
		if (vertex_lock && (vertex_lock[v] & 1))
			continue;
		vertex_positions[v * stride + 2] += 0.25f;
	}
	*result_error = 0.f;
	// Shrink by one triangle so the build can converge while indices still cover all lifted verts.
	return index_count > 3 ? index_count - 3 : index_count;
}

int main()
{
	std::vector<unsigned int> idx;
	std::vector<float> pos;
	makeTwoQuadMesh(idx, pos);
	clodMesh mesh = makeMesh(idx, pos);

	clodConfig config = clodDefaultConfig(16);
	Bake stock = runBake(config, mesh);
	assert(stock.next_id > 0);
	assert(stock.indices.size() > 0);

	// Hook left at NULL (default): a second bake must be bit-identical.
	Bake stock2 = runBake(config, mesh);
	assert(stock.next_id == stock2.next_id);
	assert(stock.indices == stock2.indices);
	assert(stock.errors.size() == stock2.errors.size());
	for (size_t i = 0; i < stock.errors.size(); ++i)
		assert(stock.errors[i] == stock2.errors[i]);

	printf("stock identity ok, groups=%d indices=%zu\n", stock.next_id, stock.indices.size());

	clodConfig hooked = clodDefaultConfig(16);
	hooked.simplify_fallback_sloppy = false;
	hooked.simplify_fallback_permissive = false;
	Bake stock_nf = runBake(hooked, mesh);
	PassCtx pctx;
	pctx.base = hooked;
	hooked.simplify = passthroughSimplify;
	hooked.simplify_context = &pctx;
	Bake hook_nf = runBake(hooked, mesh);
	assert(stock_nf.indices == hook_nf.indices);
	printf("passthrough hook ok\n");

	for (size_t g = 0; g < stock.cluster_records.size(); ++g)
		for (size_t c = 0; c < stock.cluster_records[g].size(); ++c)
			assert(!stock.cluster_records[g][c].had_positions);

	clodConfig lifted = clodDefaultConfig(16);
	lifted.simplify_fallback_sloppy = false;
	lifted.simplify_fallback_permissive = false;
	lifted.simplify_threshold = 2.f;
	lifted.simplify = liftInterior;
	Bake lifted_bake = runBake(lifted, mesh);
	assert(lifted_bake.cluster_records.size() > 0);
	for (size_t g = 0; g < lifted_bake.errors.size(); ++g)
		assert(lifted_bake.errors[g] >= 0.24f || lifted_bake.errors[g] == FLT_MAX);

	std::map<unsigned, float> seam_z;
	bool saw_lift = false;
	for (size_t g = 0; g < lifted_bake.cluster_records.size(); ++g)
	{
		for (size_t c = 0; c < lifted_bake.cluster_records[g].size(); ++c)
		{
			const ClusterRecord& rec = lifted_bake.cluster_records[g][c];
			assert(rec.had_positions);
			assert(rec.positions_stride == 12);
			size_t stride = rec.positions_stride / sizeof(float);
			for (size_t v = 0; v < lifted_bake.mesh_vertex_count; ++v)
			{
				float z = rec.positions[v * stride + 2];
				if (z >= 0.24f)
					saw_lift = true;
				else
				{
					assert(z == 0.f);
					std::map<unsigned, float>::iterator it = seam_z.find(unsigned(v));
					if (it == seam_z.end())
						seam_z[unsigned(v)] = z;
					else
						assert(it->second == z);
				}
			}
		}
	}
	assert(saw_lift);
	printf("lift interior ok, groups=%d\n", lifted_bake.next_id);

	return 0;
}