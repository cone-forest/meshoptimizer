#define CLUSTERLOD_IMPLEMENTATION
#include "meshoptimizer.h"
#include "clusterlod.h"

#include <assert.h>
#include <stdio.h>
#include <vector>
#include <string.h>

struct Bake
{
	std::vector<unsigned int> indices;
	std::vector<int> groups; // group id per cluster block
	std::vector<float> errors;
	int next_id;
};

static int recordGroup(void* ctx, clodGroup group, const clodCluster* clusters, size_t cluster_count)
{
	Bake* bake = (Bake*)ctx;
	int id = bake->next_id++;
	bake->errors.push_back(group.simplified.error);
	for (size_t i = 0; i < cluster_count; ++i)
	{
		bake->indices.insert(bake->indices.end(), clusters[i].indices, clusters[i].indices + clusters[i].index_count);
		bake->indices.push_back(0xFFFFFFFFu); // cluster separator
	}
	bake->groups.push_back(int(cluster_count));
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

	return 0;
}