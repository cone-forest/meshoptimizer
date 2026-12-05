#define CLUSTERLOD_IMPLEMENTATION
#include "meshoptimizer.h"
#include "clusterlod.h"
#include "clusterlod_diffsimp.h"
#include "clusterlod_chain.h"
#include "clusterlod_quality_gates.h"
#include "diffsimp/src/forward.h"
#include "diffsimp/src/history_internal.h"

#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <vector>
#include <string>
#include <string.h>
#include <map>

struct ClusterRecord
{
	bool had_positions;
	std::vector<float> positions;
	size_t vertex_count;
	size_t positions_stride;
	int refined;
	std::vector<unsigned int> cluster_indices;
};

struct Bake
{
	std::vector<unsigned int> indices;
	std::vector<int> groups; // cluster count per emitted group
	std::vector<float> errors;
	std::vector<int> depths;
	std::vector<std::vector<ClusterRecord>> cluster_records;
	size_t mesh_vertex_count;
	int next_id;
};

static int recordGroup(void* ctx, clodGroup group, const clodCluster* clusters, size_t cluster_count)
{
	Bake* bake = (Bake*)ctx;
	int id = bake->next_id++;
	bake->errors.push_back(group.simplified.error);
	bake->depths.push_back(group.depth);
	std::vector<ClusterRecord> group_records;
	for (size_t i = 0; i < cluster_count; ++i)
	{
		bake->indices.insert(bake->indices.end(), clusters[i].indices, clusters[i].indices + clusters[i].index_count);
		bake->indices.push_back(0xFFFFFFFFu); // cluster separator
		ClusterRecord rec = {};
		rec.had_positions = clusters[i].vertex_positions != NULL;
		rec.vertex_count = clusters[i].vertex_count;
		rec.positions_stride = clusters[i].vertex_positions_stride;
		rec.refined = clusters[i].refined;
		rec.cluster_indices.assign(clusters[i].indices, clusters[i].indices + clusters[i].index_count);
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

struct IdentityCtx
{
	int calls = 0;
};

static size_t identitySimplify(void* simplify_context, unsigned int* destination, const unsigned int* indices, size_t index_count, float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, const unsigned char* vertex_lock, size_t target_index_count, float* result_error)
{
	(void)vertex_positions;
	(void)vertex_count;
	(void)vertex_positions_stride;
	(void)vertex_lock;
	(void)target_index_count;
	IdentityCtx* ctx = (IdentityCtx*)simplify_context;
	if (ctx)
		ctx->calls++;
	memcpy(destination, indices, index_count * sizeof(unsigned int));
	*result_error = 0.f;
	return index_count;
}

static void checkDag(const Bake& bake)
{
	assert(bake.errors.size() == bake.cluster_records.size());
	assert(bake.errors.size() == bake.depths.size());
	assert(bake.next_id == int(bake.errors.size()));

	bool any_terminal = false;
	bool any_nonterminal = false;

	for (size_t g = 0; g < bake.errors.size(); ++g)
	{
		float err = bake.errors[g];
		if (err == FLT_MAX)
			any_terminal = true;
		else
		{
			any_nonterminal = true;
			assert(err >= 0.f && err < FLT_MAX);
		}

		for (size_t c = 0; c < bake.cluster_records[g].size(); ++c)
		{
			int refined = bake.cluster_records[g][c].refined;
			if (refined == -1)
				continue;
			assert(refined >= 0);
			assert(refined < int(g));
			if (err != FLT_MAX)
				assert(err >= bake.errors[size_t(refined)]);
		}
	}

	assert(any_terminal);
	assert(any_nonterminal);
}

static const std::vector<float>* groupPositions(const std::vector<ClusterRecord>& clusters)
{
	if (clusters.empty() || !clusters[0].had_positions)
		return NULL;
	return &clusters[0].positions;
}

static void checkReferencedPositions(const Bake& bake, const std::vector<float>& original, bool require_match)
{
	bool saw_move = false;
	for (size_t g = 0; g < bake.cluster_records.size(); ++g)
	{
		const std::vector<float>* pos = groupPositions(bake.cluster_records[g]);
		if (!pos)
		{
			assert(!require_match);
			continue;
		}
		assert(bake.cluster_records[g][0].positions_stride == sizeof(float) * 3);
		for (size_t c = 0; c < bake.cluster_records[g].size(); ++c)
		{
			const ClusterRecord& rec = bake.cluster_records[g][c];
			for (size_t i = 0; i < rec.cluster_indices.size(); ++i)
			{
				unsigned int v = rec.cluster_indices[i];
				assert(v < bake.mesh_vertex_count);
				float dx = (*pos)[v * 3 + 0] - original[v * 3 + 0];
				float dy = (*pos)[v * 3 + 1] - original[v * 3 + 1];
				float dz = (*pos)[v * 3 + 2] - original[v * 3 + 2];
				if (dx * dx + dy * dy + dz * dz > 1e-12f)
					saw_move = true;
				if (require_match)
				{
					assert((*pos)[v * 3 + 0] == original[v * 3 + 0]);
					assert((*pos)[v * 3 + 1] == original[v * 3 + 1]);
					assert((*pos)[v * 3 + 2] == original[v * 3 + 2]);
				}
			}
		}
	}
	if (!require_match)
		assert(saw_move);
}

static void checkLockedSeams(const Bake& bake, const std::vector<float>& original)
{
	int max_depth = 0;
	for (size_t g = 0; g < bake.depths.size(); ++g)
		if (bake.depths[g] > max_depth)
			max_depth = bake.depths[g];

	// Use the first group of each depth (pre-hook snapshot of depth entry)
	// rather than the last group of depth-1, which predates its own moves.
	std::vector<const std::vector<float>*> level_start(size_t(max_depth) + 1, NULL);
	for (size_t g = 0; g < bake.depths.size(); ++g)
	{
		const std::vector<float>* pos = groupPositions(bake.cluster_records[g]);
		int d = bake.depths[g];
		if (pos && !level_start[size_t(d)])
			level_start[size_t(d)] = pos;
	}

	for (int d = 0; d <= max_depth; ++d)
	{
		const std::vector<float>* incoming = (d == 0) ? &original : level_start[size_t(d)];
		assert(incoming);

		std::map<unsigned int, int> groups_using;
		std::map<unsigned int, std::vector<float> > seen_x, seen_y, seen_z;
		for (size_t g = 0; g < bake.depths.size(); ++g)
		{
			if (bake.depths[g] != d)
				continue;
			const std::vector<float>* pos = groupPositions(bake.cluster_records[g]);
			assert(pos);
			std::map<unsigned int, int> local;
			for (size_t c = 0; c < bake.cluster_records[g].size(); ++c)
				for (size_t i = 0; i < bake.cluster_records[g][c].cluster_indices.size(); ++i)
					local[bake.cluster_records[g][c].cluster_indices[i]] = 1;
			for (std::map<unsigned int, int>::iterator it = local.begin(); it != local.end(); ++it)
			{
				unsigned int v = it->first;
				groups_using[v] += 1;
				seen_x[v].push_back((*pos)[v * 3 + 0]);
				seen_y[v].push_back((*pos)[v * 3 + 1]);
				seen_z[v].push_back((*pos)[v * 3 + 2]);
			}
		}

		for (std::map<unsigned int, int>::iterator it = groups_using.begin(); it != groups_using.end(); ++it)
		{
			if (it->second < 2)
				continue;
			unsigned int v = it->first;
			float ix = (*incoming)[v * 3 + 0];
			float iy = (*incoming)[v * 3 + 1];
			float iz = (*incoming)[v * 3 + 2];
			for (size_t s = 0; s < seen_x[v].size(); ++s)
			{
				assert(seen_x[v][s] == ix);
				assert(seen_y[v][s] == iy);
				assert(seen_z[v][s] == iz);
			}
		}
	}
}

struct ShiftCtx
{
	int calls = 0;
	std::vector<std::vector<float>> before;
	std::vector<std::vector<float>> after;
};

static void snapshotPositions(std::vector<float>& dst, const float* vertex_positions, size_t vertex_count, size_t stride_floats)
{
	dst.resize(vertex_count * 3);
	for (size_t v = 0; v < vertex_count; ++v)
	{
		dst[v * 3 + 0] = vertex_positions[v * stride_floats + 0];
		dst[v * 3 + 1] = vertex_positions[v * stride_floats + 1];
		dst[v * 3 + 2] = vertex_positions[v * stride_floats + 2];
	}
}

// Moves every unlocked vertex and returns the input unchanged, so every group
// is stuck. Abandoned placement must not leak into the next group's input.
static size_t shiftStuck(void* simplify_context, unsigned int* destination, const unsigned int* indices, size_t index_count, float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, const unsigned char* vertex_lock, size_t target_index_count, float* result_error)
{
	(void)target_index_count;
	ShiftCtx* ctx = (ShiftCtx*)simplify_context;
	size_t stride = vertex_positions_stride / sizeof(float);
	std::vector<float> snap;
	snapshotPositions(snap, vertex_positions, vertex_count, stride);
	ctx->before.push_back(snap);
	std::vector<unsigned char> seen(vertex_count, 0);
	for (size_t i = 0; i < index_count; ++i)
	{
		unsigned int v = indices[i];
		if (v >= vertex_count || seen[v])
			continue;
		seen[v] = 1;
		if (vertex_lock && (vertex_lock[v] & 1))
			continue;
		vertex_positions[v * stride + 2] += 3.f;
	}
	snapshotPositions(snap, vertex_positions, vertex_count, stride);
	ctx->after.push_back(snap);
	ctx->calls++;
	memcpy(destination, indices, index_count * sizeof(unsigned int));
	*result_error = 0.f;
	return index_count;
}

// Successful refine: drop one triangle and lift unlocked vertices by 1.
// Parent groups must publish the pre-hook snapshot, not this call's result.
static size_t shiftRefine(void* simplify_context, unsigned int* destination, const unsigned int* indices, size_t index_count, float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, const unsigned char* vertex_lock, size_t target_index_count, float* result_error)
{
	(void)target_index_count;
	ShiftCtx* ctx = (ShiftCtx*)simplify_context;
	size_t stride = vertex_positions_stride / sizeof(float);
	std::vector<float> snap;
	snapshotPositions(snap, vertex_positions, vertex_count, stride);
	ctx->before.push_back(snap);
	std::vector<unsigned char> seen(vertex_count, 0);
	for (size_t i = 0; i < index_count; ++i)
	{
		unsigned int v = indices[i];
		if (v >= vertex_count || seen[v])
			continue;
		seen[v] = 1;
		if (vertex_lock && (vertex_lock[v] & 1))
			continue;
		vertex_positions[v * stride + 2] += 1.f;
	}
	snapshotPositions(snap, vertex_positions, vertex_count, stride);
	ctx->after.push_back(snap);
	ctx->calls++;
	memcpy(destination, indices, index_count * sizeof(unsigned int));
	*result_error = 0.f;
	return index_count > 3 ? index_count - 3 : index_count;
}

static bool same3(const std::vector<float>& a, const std::vector<float>& b, size_t v, float eps)
{
	for (int k = 0; k < 3; ++k)
		if (fabsf(a[v * 3 + k] - b[v * 3 + k]) > eps)
			return false;
	return true;
}

static std::vector<float> ripple(const std::vector<float>& pos)
{
	std::vector<float> wavy = pos;
	for (size_t v = 0; v < wavy.size() / 3; ++v)
		wavy[v * 3 + 2] = 0.07f * float((v * 3) % 5);
	return wavy;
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

	// Sloppy fallback must not run when a hook is installed, even if the hook
	// returns the input unchanged and simplify_fallback_sloppy stays at the default.
	clodConfig identity_cfg = clodDefaultConfig(16);
	assert(identity_cfg.simplify_fallback_sloppy);
	IdentityCtx ictx = {};
	identity_cfg.simplify = identitySimplify;
	identity_cfg.simplify_context = &ictx;
	Bake identity_bake = runBake(identity_cfg, mesh);
	assert(ictx.calls > 0);
	size_t identity_indices = 0;
	for (size_t g = 0; g < identity_bake.cluster_records.size(); ++g)
	{
		assert(identity_bake.errors[g] == FLT_MAX);
		for (size_t c = 0; c < identity_bake.cluster_records[g].size(); ++c)
			identity_indices += identity_bake.cluster_records[g][c].cluster_indices.size();
	}
	assert(identity_indices == mesh.index_count);
	printf("sloppy not used on the hook path, calls=%d\n", ictx.calls);

	// Stuck groups restore the pre-hook buffer. A later group must not see the
	// abandoned placement, and every emitted group publishes that pre-hook snapshot.
	{
		ShiftCtx sctx = {};
		clodConfig stuck_cfg = clodDefaultConfig(16);
		// One cluster per group so a later group in the same pass can observe a leak.
		stuck_cfg.partition_size = 1;
		stuck_cfg.simplify = shiftStuck;
		stuck_cfg.simplify_context = &sctx;
		Bake stuck_bake = runBake(stuck_cfg, mesh);
		assert(sctx.calls > 1);
		assert(sctx.before.size() == size_t(sctx.calls));
		for (int c = 0; c < sctx.calls; ++c)
		{
			assert(sctx.before[size_t(c)].size() == pos.size());
			for (size_t v = 0; v < mesh.vertex_count; ++v)
				assert(same3(sctx.before[size_t(c)], pos, v, 0.f));
		}
		for (size_t g = 0; g < stuck_bake.cluster_records.size(); ++g)
		{
			const std::vector<float>* pub = groupPositions(stuck_bake.cluster_records[g]);
			assert(pub);
			for (size_t c = 0; c < stuck_bake.cluster_records[g].size(); ++c)
				for (size_t i = 0; i < stuck_bake.cluster_records[g][c].cluster_indices.size(); ++i)
				{
					unsigned int v = stuck_bake.cluster_records[g][c].cluster_indices[i];
					assert(same3(*pub, pos, v, 0.f));
				}
		}
		printf("stuck position rollback ok, calls=%d\n", sctx.calls);
	}

	// Successful refine publishes the parent at pre-hook positions. The next
	// level's buffer for a moved survivor is this hook's post-collapse result.
	{
		ShiftCtx sctx = {};
		clodConfig shift_cfg = clodDefaultConfig(16);
		shift_cfg.simplify_fallback_sloppy = false;
		shift_cfg.simplify_fallback_permissive = false;
		shift_cfg.simplify_threshold = 2.f;
		shift_cfg.simplify = shiftRefine;
		shift_cfg.simplify_context = &sctx;
		Bake shift_bake = runBake(shift_cfg, mesh);
		assert(sctx.calls > 0);
		int moved_parents = 0;
		int child_matches_post = 0;
		for (size_t g = 0; g < shift_bake.cluster_records.size(); ++g)
		{
			if (g >= sctx.before.size())
				continue;
			if (shift_bake.errors[g] == FLT_MAX)
				continue;
			const std::vector<float>* pub = groupPositions(shift_bake.cluster_records[g]);
			assert(pub);
			for (size_t c = 0; c < shift_bake.cluster_records[g].size(); ++c)
			{
				for (size_t i = 0; i < shift_bake.cluster_records[g][c].cluster_indices.size(); ++i)
				{
					unsigned int v = shift_bake.cluster_records[g][c].cluster_indices[i];
					if (same3(sctx.before[g], sctx.after[g], v, 0.f))
						continue;
					assert(same3(*pub, sctx.before[g], v, 0.f));
					assert(!same3(*pub, sctx.after[g], v, 1e-4f));
					moved_parents++;

					for (size_t cg = 0; cg < shift_bake.cluster_records.size(); ++cg)
					{
						bool is_child = false;
						bool uses = false;
						for (size_t cc = 0; cc < shift_bake.cluster_records[cg].size(); ++cc)
						{
							if (shift_bake.cluster_records[cg][cc].refined == int(g))
								is_child = true;
							for (size_t k = 0; k < shift_bake.cluster_records[cg][cc].cluster_indices.size(); ++k)
								if (shift_bake.cluster_records[cg][cc].cluster_indices[k] == v)
									uses = true;
						}
						if (!is_child || !uses)
							continue;
						const std::vector<float>* cpos = groupPositions(shift_bake.cluster_records[cg]);
						assert(cpos);
						assert(same3(*cpos, sctx.after[g], v, 1e-4f));
						child_matches_post++;
						break;
					}
				}
			}
		}
		assert(moved_parents > 0);
		assert(child_matches_post > 0);
		printf("parent pre-hook positions ok, moved=%d child_post=%d\n", moved_parents, child_matches_post);
	}

	std::vector<float> wavy = ripple(pos);
	clodMesh wavy_mesh = makeMesh(idx, wavy);

	clodDiffsimpContext snap_ctx = {};
	snap_ctx.snap_to_survivor = 1;
	snap_ctx.group_histories = new std::vector<diffsimp_History*>();
	clodConfig snap_cfg = clodDefaultConfig(16);
	clodUseDiffsimp(&snap_cfg, &snap_ctx);
	Bake snap_bake = runBake(snap_cfg, wavy_mesh);
	checkDag(snap_bake);
	checkReferencedPositions(snap_bake, wavy, true);
	checkLockedSeams(snap_bake, wavy);
	assert(snap_ctx.group_histories->size() > 0);
	for (size_t h = 0; h < snap_ctx.group_histories->size(); ++h)
	{
		assert((*snap_ctx.group_histories)[h] != NULL);
		diffsimp_historyDestroy((*snap_ctx.group_histories)[h]);
	}
	delete snap_ctx.group_histories;
	printf("diffsimp snap dag ok, groups=%d\n", snap_bake.next_id);

	clodDiffsimpContext free_ctx = {};
	free_ctx.snap_to_survivor = 0;
	free_ctx.group_histories = NULL;
	clodConfig free_cfg = clodDefaultConfig(16);
	clodUseDiffsimp(&free_cfg, &free_ctx);
	Bake free_bake = runBake(free_cfg, wavy_mesh);
	checkDag(free_bake);
	checkReferencedPositions(free_bake, wavy, false);
	checkLockedSeams(free_bake, wavy);
	for (size_t g = 0; g < free_bake.errors.size(); ++g)
		assert(free_bake.errors[g] == FLT_MAX || (free_bake.errors[g] >= 0.f && free_bake.errors[g] < FLT_MAX));
	printf("diffsimp free dag ok, groups=%d\n", free_bake.next_id);

	// Multi-depth bake where the last group of depth 0 moves interior vertices
	// that become locked seams at depth 1 (regression for level_end vs level_start).
	{
		std::vector<float> big_pos;
		std::vector<unsigned int> big_idx;
		const int BN = 16;
		for (int y = 0; y <= BN; ++y)
			for (int x = 0; x <= BN; ++x)
			{
				big_pos.push_back(float(x));
				big_pos.push_back(float(y));
				big_pos.push_back(0.07f * float(((y * (BN + 1) + x) * 3) % 5));
			}
		for (int y = 0; y < BN; ++y)
			for (int x = 0; x < BN; ++x)
			{
				unsigned int a = unsigned(y * (BN + 1) + x);
				unsigned int b = a + 1;
				unsigned int c = a + unsigned(BN + 1);
				unsigned int d = c + 1;
				big_idx.push_back(a); big_idx.push_back(b); big_idx.push_back(d);
				big_idx.push_back(a); big_idx.push_back(d); big_idx.push_back(c);
			}
		clodMesh big_mesh = makeMesh(big_idx, big_pos);
		clodDiffsimpContext big_ctx = {};
		clodConfig big_cfg = clodDefaultConfig(16);
		clodUseDiffsimp(&big_cfg, &big_ctx);
		Bake big_bake = runBake(big_cfg, big_mesh);
		checkDag(big_bake);
		checkLockedSeams(big_bake, big_pos);
		printf("diffsimp multi-group seams ok, groups=%d\n", big_bake.next_id);
	}

	// DiffSimp parents publish positions from before that group's hook. A moved
	// survivor's published position matches the history input, not the placement
	// this simplify writes for the next level.
	{
		clodDiffsimpContext pos_ctx = {};
		pos_ctx.snap_to_survivor = 0;
		pos_ctx.group_histories = new std::vector<diffsimp_History*>();
		clodConfig pos_cfg = clodDefaultConfig(16);
		clodUseDiffsimp(&pos_cfg, &pos_ctx);
		Bake pos_bake = runBake(pos_cfg, wavy_mesh);
		std::vector<diffsimp_History*>& histories = *pos_ctx.group_histories;
		int moved = 0;
		int child_post = 0;
		for (size_t g = 0; g < pos_bake.cluster_records.size(); ++g)
		{
			if (g >= histories.size() || histories[g] == NULL)
				continue;
			if (pos_bake.errors[g] == FLT_MAX)
				continue;
			const diffsimp_History* h = histories[g];
			const std::vector<float>* pub = groupPositions(pos_bake.cluster_records[g]);
			assert(pub);
			assert(h->original_positions.size() == pos_bake.mesh_vertex_count * 3);

			std::vector<float> post(h->original_positions.size());
			diffsimp_Mesh replay_mesh = {};
			replay_mesh.indices = h->original_indices.data();
			replay_mesh.index_count = h->original_indices.size();
			replay_mesh.vertex_positions = h->original_positions.data();
			replay_mesh.vertex_count = h->vertex_count;
			replay_mesh.vertex_positions_stride = sizeof(float) * 3;
			if (h->vertex_lock.size() == h->vertex_count)
				replay_mesh.vertex_lock = h->vertex_lock.data();
			diffsimp_replayForward(post.data(), NULL, NULL, h, &replay_mesh);

			for (size_t c = 0; c < pos_bake.cluster_records[g].size(); ++c)
			{
				for (size_t i = 0; i < pos_bake.cluster_records[g][c].cluster_indices.size(); ++i)
				{
					unsigned int v = pos_bake.cluster_records[g][c].cluster_indices[i];
					assert(v < pos_bake.mesh_vertex_count);
					assert(same3(*pub, h->original_positions, v, 1e-5f));
					if (same3(h->original_positions, post, v, 1e-5f))
						continue;
					assert(!same3(*pub, post, v, 1e-4f));
					moved++;
					for (size_t cg = 0; cg < pos_bake.cluster_records.size(); ++cg)
					{
						bool is_child = false;
						bool uses = false;
						for (size_t cc = 0; cc < pos_bake.cluster_records[cg].size(); ++cc)
						{
							if (pos_bake.cluster_records[cg][cc].refined == int(g))
								is_child = true;
							for (size_t k = 0; k < pos_bake.cluster_records[cg][cc].cluster_indices.size(); ++k)
								if (pos_bake.cluster_records[cg][cc].cluster_indices[k] == v)
									uses = true;
						}
						if (!is_child || !uses)
							continue;
						const std::vector<float>* cpos = groupPositions(pos_bake.cluster_records[cg]);
						assert(cpos);
						assert(same3(*cpos, post, v, 1e-3f));
						child_post++;
						break;
					}
				}
			}
		}
		assert(moved > 0);
		for (size_t h = 0; h < histories.size(); ++h)
			diffsimp_historyDestroy(histories[h]);
		delete pos_ctx.group_histories;
		printf("diffsimp parent pre-hook positions ok, moved=%d child_post=%d\n", moved, child_post);
	}

	// Chained VJP: gradients of a coarse cut reach a vertex removed by the
	// first DiffSimp. group_histories is hook-call order, including any
	// group clodBuild later marks terminal, and it is one shorter than the
	// emitted list when the final root cluster is output with no hook call.
	// clodChainBindHistories keeps that index alignment. It does not pack
	// histories down onto the non-terminal subset.
	{
		clodDiffsimpContext chain_ctx = {};
		chain_ctx.snap_to_survivor = 0;
		chain_ctx.group_histories = new std::vector<diffsimp_History*>();
		clodConfig chain_cfg = clodDefaultConfig(16);
		clodUseDiffsimp(&chain_cfg, &chain_ctx);
		Bake chain_bake = runBake(chain_cfg, wavy_mesh);
		std::vector<diffsimp_History*>& histories = *chain_ctx.group_histories;
		assert(histories.size() + 1 == chain_bake.groups.size() || histories.size() == chain_bake.groups.size());
		assert(histories.size() >= 2);

		std::vector<clodGroupRecord> records(chain_bake.groups.size());
		clodChainBindHistories(records.data(), chain_bake.depths.data(), chain_bake.errors.data(), records.size(), histories.data(), histories.size(), chain_bake.mesh_vertex_count);

		int depths_with_history = 0;
		int prev_depth = -1;
		size_t kept = 0;
		for (size_t i = 0; i < records.size(); ++i)
		{
			const bool terminal = chain_bake.errors[i] == FLT_MAX;
			const bool has_hook = i < histories.size();
			if (has_hook && !terminal)
			{
				assert(records[i].history == histories[i]);
				kept++;
				if (records[i].depth != prev_depth)
				{
					depths_with_history++;
					prev_depth = records[i].depth;
				}
			}
			else
				assert(records[i].history == NULL);
			assert(records[i].group_id == int(i));
			assert(records[i].vertex_count == chain_bake.mesh_vertex_count);
		}
		assert(depths_with_history >= 2);
		assert(kept >= 2);

		int coarse = -1;
		for (size_t i = 0; i < records.size(); ++i)
			if (records[i].history)
				coarse = int(i);
		assert(coarse >= 0);

		const size_t n = chain_bake.mesh_vertex_count;
		std::vector<unsigned char> cut(n, 0);
		for (size_t g = 0; g < chain_bake.cluster_records.size(); ++g)
			for (size_t c = 0; c < chain_bake.cluster_records[g].size(); ++c)
			{
				if (chain_bake.cluster_records[g][c].refined != coarse)
					continue;
				const std::vector<unsigned int>& ind = chain_bake.cluster_records[g][c].cluster_indices;
				for (size_t k = 0; k < ind.size(); ++k)
					if (ind[k] < n)
						cut[ind[k]] = 1;
			}
		size_t ncut = 0;
		for (size_t v = 0; v < n; ++v)
			ncut += cut[v];
		assert(ncut > 0);

		std::vector<float> g_cut(n * 3, 0.f);
		for (size_t v = 0; v < n; ++v)
			if (cut[v])
			{
				g_cut[3 * v + 0] = 1.f;
				g_cut[3 * v + 1] = 1.f;
				g_cut[3 * v + 2] = 1.f;
			}

		diffsimp_Mesh original = {};
		original.indices = idx.data();
		original.index_count = idx.size();
		original.vertex_positions = wavy.data();
		original.vertex_count = n;
		original.vertex_positions_stride = 12;

		std::vector<float> g_input(n * 3, 0.f);
		clodChainBackward(g_input.data(), g_cut.data(), records.data(), records.size(), &original);

		// A vertex in the depth-0 group that is absent from the next level
		// was removed by the first simplify. Its cut gradient has to travel
		// through C_sigma; it is not itself a cut vertex.
		std::vector<unsigned char> removed(n, 0);
		std::vector<unsigned char> survived(n, 0);
		const int fine_depth = records[0].depth;
		for (size_t g = 0; g < chain_bake.depths.size(); ++g)
		{
			if (chain_bake.depths[g] != fine_depth || !records[g].history)
				continue;
			for (size_t c = 0; c < chain_bake.cluster_records[g].size(); ++c)
			{
				const std::vector<unsigned int>& ind = chain_bake.cluster_records[g][c].cluster_indices;
				for (size_t k = 0; k < ind.size(); ++k)
					if (ind[k] < n)
						removed[ind[k]] = 1;
			}
			for (size_t p = 0; p < chain_bake.cluster_records.size(); ++p)
				for (size_t c = 0; c < chain_bake.cluster_records[p].size(); ++c)
				{
					if (chain_bake.cluster_records[p][c].refined != int(g))
						continue;
					const std::vector<unsigned int>& ind = chain_bake.cluster_records[p][c].cluster_indices;
					for (size_t k = 0; k < ind.size(); ++k)
						if (ind[k] < n)
							survived[ind[k]] = 1;
				}
		}
		int best = -1;
		float best_mag = 0.f;
		for (size_t v = 0; v < n; ++v)
		{
			if (!removed[v] || survived[v] || cut[v])
				continue;
			float mag = fabsf(g_input[3 * v]) + fabsf(g_input[3 * v + 1]) + fabsf(g_input[3 * v + 2]);
			if (mag > best_mag)
			{
				best_mag = mag;
				best = int(v);
			}
		}
		assert(best >= 0);
		assert(best_mag > 1e-2f);

		auto replayLoss = [&](const std::vector<float>& base) {
			std::vector<float> cur = base;
			std::vector<float> out(n * 3);
			for (size_t i = 0; i < records.size(); ++i)
			{
				if (!records[i].history)
					continue;
				diffsimp_Mesh replay_mesh = {};
				replay_mesh.indices = original.indices;
				replay_mesh.index_count = original.index_count;
				replay_mesh.vertex_positions = cur.data();
				replay_mesh.vertex_count = n;
				replay_mesh.vertex_positions_stride = 12;
				diffsimp_replayForward(out.data(), NULL, NULL, records[i].history, &replay_mesh);
				cur.swap(out);
			}
			double loss = 0.0;
			for (size_t v = 0; v < n; ++v)
				if (cut[v])
					loss += double(cur[3 * v]) + double(cur[3 * v + 1]) + double(cur[3 * v + 2]);
			return loss;
		};

		const float eps = 1e-4f;
		for (int k = 0; k < 3; ++k)
		{
			std::vector<float> pos_p = wavy, pos_m = wavy;
			pos_p[3 * best + k] += eps;
			pos_m[3 * best + k] -= eps;
			double fd = (replayLoss(pos_p) - replayLoss(pos_m)) / (2.0 * double(eps));
			double err = fabs(double(g_input[3 * best + k]) - fd);
			assert(err < 5e-3);
		}
		printf("chain backward fd ok, removed vertex=%d |g|=%g depths=%d\n", best, best_mag, depths_with_history);

		// Verify clodChainReplay reproduces every emitted bake snapshot.
		std::vector<std::vector<float>> snaps(records.size(), std::vector<float>(n * 3, 0.f));
		std::vector<float*> snap_ptrs(records.size());
		std::vector<const float*> snap_cptrs(records.size());
		for (size_t i = 0; i < records.size(); ++i)
		{
			snap_ptrs[i] = snaps[i].data();
			snap_cptrs[i] = snaps[i].data();
		}
		clodChainReplay(snap_ptrs.data(), NULL, wavy.data(), records.data(), records.size(), n);
		for (size_t g = 0; g < records.size(); ++g)
		{
			const std::vector<float>* pub = groupPositions(chain_bake.cluster_records[g]);
			if (!pub)
				continue;
			for (size_t c = 0; c < chain_bake.cluster_records[g].size(); ++c)
				for (size_t k = 0; k < chain_bake.cluster_records[g][c].cluster_indices.size(); ++k)
				{
					unsigned int v = chain_bake.cluster_records[g][c].cluster_indices[k];
					assert(same3(snaps[g], *pub, v, 1e-4f));
				}
		}

		// Verify clodChainBackwardSnapshots on perturbed base_positions with a
		// multi-group loss (one intermediate group + the trailing root group).
		std::vector<float> perturbed = wavy;
		for (size_t v = 0; v < n; ++v)
		{
			perturbed[3 * v + 0] += 0.002f * sinf(float(v));
			perturbed[3 * v + 1] += 0.002f * cosf(float(v));
			perturbed[3 * v + 2] += 0.002f * sinf(float(v * 3));
		}
		clodChainReplay(snap_ptrs.data(), NULL, perturbed.data(), records.data(), records.size(), n);

		size_t mid_group = 0;
		for (size_t i = 1; i + 1 < records.size(); ++i)
		{
			if (records[i].depth > records[0].depth)
			{
				mid_group = i;
				break;
			}
		}
		assert(mid_group > 0);
		size_t last_group = records.size() - 1;

		std::vector<std::vector<float>> g_grp(records.size(), std::vector<float>(n * 3, 0.f));
		std::vector<const float*> g_grp_ptrs(records.size(), NULL);
		for (size_t v = 0; v < n; ++v)
		{
			if (cut[v])
			{
				g_grp[last_group][3 * v + 0] = 1.f;
				g_grp[last_group][3 * v + 1] = -0.5f;
				g_grp[last_group][3 * v + 2] = 0.25f;
			}
		}
		for (size_t c = 0; c < chain_bake.cluster_records[mid_group].size(); ++c)
		{
			const std::vector<unsigned int>& ind = chain_bake.cluster_records[mid_group][c].cluster_indices;
			for (size_t k = 0; k < ind.size(); ++k)
			{
				unsigned int v = ind[k];
				if (v < n)
				{
					g_grp[mid_group][3 * v + 0] = 0.3f;
					g_grp[mid_group][3 * v + 1] = 0.6f;
					g_grp[mid_group][3 * v + 2] = -0.2f;
				}
			}
		}
		g_grp_ptrs[mid_group] = g_grp[mid_group].data();
		g_grp_ptrs[last_group] = g_grp[last_group].data();

		std::vector<float> g_multi(n * 3, 0.f);
		clodChainBackwardSnapshots(g_multi.data(), g_grp_ptrs.data(), NULL, snap_cptrs.data(), records.data(), records.size(), &original);

		auto multiReplayLoss = [&](const std::vector<float>& base) {
			std::vector<std::vector<float>> tmp(records.size(), std::vector<float>(n * 3, 0.f));
			std::vector<float*> tptrs(records.size());
			for (size_t i = 0; i < records.size(); ++i)
				tptrs[i] = tmp[i].data();
			clodChainReplay(tptrs.data(), NULL, base.data(), records.data(), records.size(), n);
			double l = 0.0;
			for (size_t k = 0; k < n * 3; ++k)
				l += double(g_grp[mid_group][k]) * double(tmp[mid_group][k]) + double(g_grp[last_group][k]) * double(tmp[last_group][k]);
			return l;
		};

		for (int k = 0; k < 3; ++k)
		{
			std::vector<float> pos_p = perturbed, pos_m = perturbed;
			pos_p[3 * best + k] += eps;
			pos_m[3 * best + k] -= eps;
			double fd = (multiReplayLoss(pos_p) - multiReplayLoss(pos_m)) / (2.0 * double(eps));
			double err = fabs(double(g_multi[3 * best + k]) - fd);
			(void)err;
			assert(err < 5e-3);
		}
		printf("chain multi-group snapshot backward fd ok, mid=%zu last=%zu\n", mid_group, last_group);

		// Closed-loop Approach 1.5 test: push coarse-cut vertices toward a
		// shifted target via clodChainOptimize, keeping vertex 0 locked.
		struct TargetLossCtx
		{
			size_t group;
			std::vector<unsigned char> active;
			std::vector<float> target;
			size_t n;
		};
		TargetLossCtx tctx = {};
		tctx.group = last_group;
		tctx.active = cut;
		tctx.n = n;
		tctx.target = snaps[last_group];
		for (size_t v = 0; v < n; ++v)
			if (cut[v])
				tctx.target[3 * v + 2] += 0.05f;

		auto targetLossFn = [](void* ctx, const float* const* s, size_t gc, float* const* gg) -> float {
			TargetLossCtx* tc = (TargetLossCtx*)ctx;
			if (!s || tc->group >= gc || !s[tc->group])
				return 0.f;
			const float* p = s[tc->group];
			float* gp = (gg && gg[tc->group]) ? gg[tc->group] : NULL;
			double sum = 0.0;
			size_t count = 0;
			for (size_t v = 0; v < tc->n; ++v)
			{
				if (!tc->active[v])
					continue;
				count++;
				for (int k = 0; k < 3; ++k)
				{
					float d = p[3 * v + k] - tc->target[3 * v + k];
					sum += 0.5 * double(d) * double(d);
				}
			}
			float inv = count ? (1.f / float(count)) : 0.f;
			if (gp)
			{
				for (size_t v = 0; v < tc->n; ++v)
				{
					if (!tc->active[v])
						continue;
					for (int k = 0; k < 3; ++k)
						gp[3 * v + k] = (p[3 * v + k] - tc->target[3 * v + k]) * inv;
				}
			}
			return float(sum * double(inv));
		};

		std::vector<float> opt_base = wavy;
		std::vector<unsigned char> opt_lock(n, 0);
		opt_lock[0] = 1;
		std::vector<std::vector<float>> opt_snaps(records.size(), std::vector<float>(n * 3, 0.f));
		std::vector<float*> opt_snap_ptrs(records.size());
		for (size_t i = 0; i < records.size(); ++i)
			opt_snap_ptrs[i] = opt_snaps[i].data();

		clodChainOptimizeConfig ocfg = clodChainOptimizeDefaultConfig(15, 0.01f);
		ocfg.max_vertex_step = 0.02f;
		ocfg.replay_parents = 1;
		clodChainOptimizeStats ostats = clodChainOptimize(
		    opt_base.data(), opt_snap_ptrs.data(), records.data(), records.size(),
		    &original, opt_lock.data(), NULL, targetLossFn, &tctx, &ocfg);
		assert(ostats.steps_accepted > 0);
		assert(ostats.loss_final < 0.25f * ostats.loss_initial);
		assert(same3(opt_base, wavy, 0, 1e-8f));

		std::vector<std::vector<float>> check_snaps(records.size(), std::vector<float>(n * 3, 0.f));
		std::vector<float*> check_ptrs(records.size());
		for (size_t i = 0; i < records.size(); ++i)
			check_ptrs[i] = check_snaps[i].data();
		clodChainReplay(check_ptrs.data(), NULL, opt_base.data(), records.data(), records.size(), n);
		for (size_t v = 0; v < n; ++v)
			assert(same3(opt_snaps[last_group], check_snaps[last_group], (unsigned int)v, 1e-6f));
		printf("chain optimize closed-loop ok, L %.6g -> %.6g (%d/%d steps)\n",
		    ostats.loss_initial, ostats.loss_final, ostats.steps_accepted, ostats.steps_taken);

		// Every emitted cluster triangle must be non-degenerate and no DiffSimp group
		// should thrash through dozens of empty passes on a smooth grid.
		for (size_t g = 0; g < chain_bake.cluster_records.size(); ++g)
		{
			for (size_t c = 0; c < chain_bake.cluster_records[g].size(); ++c)
			{
				const std::vector<unsigned int>& ci = chain_bake.cluster_records[g][c].cluster_indices;
				for (size_t t = 0; t + 2 < ci.size(); t += 3)
					assert(ci[t] != ci[t + 1] && ci[t + 1] != ci[t + 2] && ci[t + 2] != ci[t]);
			}
		}
		for (size_t h = 0; h < histories.size(); ++h)
			assert(diffsimp_historyPassCount(histories[h]) <= 5);
		printf("diffsimp no-degen and no-thrash ok, histories=%zu\n", histories.size());

		for (size_t h = 0; h < histories.size(); ++h)
		{
			const diffsimp_History* hh = histories[h];
			assert(!hh->compact_l2g.empty());
			assert(hh->compact_passes.size() == hh->passes.size());
			for (size_t k = 1; k < hh->compact_l2g.size(); ++k)
				assert(hh->compact_l2g[k - 1] < hh->compact_l2g[k]);
		}

#ifdef DIFFSIMP_CUDA
		if (diffsimp_cudaAvailable())
		{
			std::vector<float> g_cpu(n * 3, 0.f), g_gpu(n * 3, 0.f);
			std::vector<float> g_out_group(n * 3, 0.f);
			for (size_t k = 0; k < n * 3; ++k)
				g_out_group[k] = 0.05f * float(int(k % 7) - 3);
			diffsimp_backwardCpu(g_cpu.data(), g_out_group.data(), histories[0], &original);
			diffsimp_backwardCuda(g_gpu.data(), g_out_group.data(), histories[0], &original);
			for (size_t k = 0; k < n * 3; ++k)
			{
				float diff = fabsf(g_cpu[k] - g_gpu[k]);
				(void)diff;
				assert(diff < 1e-5f);
			}
			printf("clod cuda compact backward parity ok\n");
		}
#endif

		for (size_t h = 0; h < histories.size(); ++h)
			diffsimp_historyDestroy(histories[h]);
		delete chain_ctx.group_histories;
	}

	// Custom simplify hook error must still be clamped by simplify_error_edge_limit
	// AFTER Hausdorff measurement (clodSimplifyErrorMeshes).
	{
		ShiftCtx sctx = {};
		clodConfig limit_cfg = clodDefaultConfig(16);
		limit_cfg.simplify_fallback_sloppy = false;
		limit_cfg.simplify_fallback_permissive = false;
		limit_cfg.simplify_threshold = 2.f;
		limit_cfg.simplify_error_edge_limit = 1e-3f;
		limit_cfg.simplify = shiftRefine;
		limit_cfg.simplify_context = &sctx;
		Bake limit_bake = runBake(limit_cfg, mesh);

		// Maximum edge length on the 14x14 unit-spaced grid is sqrt(2);
		// with edge_limit = 1e-3, any refined group's first-level error must be <= sqrt(2) * 1e-3.
		const float grid_edge_cap = sqrtf(2.f) * limit_cfg.simplify_error_edge_limit + 1e-5f;
		(void)grid_edge_cap;
		int checked_groups = 0;
		for (size_t g = 0; g < limit_bake.errors.size(); ++g)
		{
			if (limit_bake.errors[g] == FLT_MAX || limit_bake.errors[g] <= 0.f)
				continue;
			// Depth-0 groups have no child error accumulation so their error is strictly
			// clamped by applyEdgeLimit; all groups on this mesh start at max_edge <= sqrt(2).
			bool has_child = false;
			for (size_t c = 0; c < limit_bake.cluster_records[g].size(); ++c)
				if (limit_bake.cluster_records[g][c].refined >= 0)
					has_child = true;
			if (!has_child)
			{
				assert(limit_bake.errors[g] <= grid_edge_cap);
				checked_groups++;
			}
		}
		assert(checked_groups > 0);
		printf("custom hook applyEdgeLimit ok, groups=%d\n", checked_groups);
	}

	{
		assert(kQualityGateIouSlack == 1e-4);
		assert(kQualityGateDepthSlack == 1e-5);
		assert(kQualityGateNormalSlack == 1e-3);
		assert(kQualityGateStuckRateSlack == 0.05);
		assert(kQualityGateStuckCountSlack == 2);
		assert(qualityGateIouOk(0.99985, 0.9999));
		assert(!qualityGateIouOk(0.9997, 0.9999));
		assert(qualityGateDepthMaeOk(0.000229, 0.00022));
		assert(qualityGateNormalDegOk(0.0569, 0.0560));
		assert(qualityGateHausdorffOk(0.0100, 0.0100));
		assert(!qualityGateHausdorffOk(0.0200, 0.0100));

		float root_only[] = {0.1f, 0.2f, FLT_MAX};
		QualityGateStuckStats self = qualityGateStuckStats(root_only, 3);
		assert(self.stuck_groups == 0);
		assert(self.nonroot_groups == 2);
		assert(self.root_terminal == 1);
		assert(!qualityGateStuckRejects(self, self, NULL));

		float many_stuck[] = {FLT_MAX, FLT_MAX, FLT_MAX, FLT_MAX, 0.1f, FLT_MAX};
		QualityGateStuckStats bad = qualityGateStuckStats(many_stuck, 6);
		assert(bad.stuck_groups == 4);
		std::string stuck_reason;
		assert(qualityGateStuckRejects(bad, self, &stuck_reason));
		assert(stuck_reason.find("stuck_rate:") == 0);

		QualityGateClusterView child = {};
		child.refined = -1;
		QualityGateGroupView dag[2] = {};
		dag[0].error = 0.1f;
		dag[0].clusters = &child;
		dag[0].cluster_count = 1;
		QualityGateClusterView parent_cl = {};
		parent_cl.refined = 0;
		dag[1].error = FLT_MAX;
		dag[1].clusters = &parent_cl;
		dag[1].cluster_count = 1;
		std::string dag_reason;
		assert(qualityGateDagOk(dag, 2, &dag_reason));
		dag[1].error = 0.05f;
		assert(!qualityGateDagOk(dag, 2, &dag_reason));
		assert(dag_reason.find("dagOk:") == 0);

		checkDag(free_bake);
		checkLockedSeams(free_bake, wavy);
		printf("quality gates contract ok\n");
	}

	return 0;
}