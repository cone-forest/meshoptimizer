// SPDX-License-Identifier: MIT

#define CLUSTERLOD_IMPLEMENTATION
#include "meshoptimizer.h"
#include "clusterlod.h"
#include "clusterlod_chain.h"
#include "clusterlod_diffsimp.h"
#include "diffsimp.h"
#include "diffsimp/src/forward.h"
#include "diffsimp/src/history_internal.h"
#include "diffsimp_py.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <float.h>
#include <vector>

namespace
{

struct PyCluster
{
	int refined;
	std::vector<unsigned int> indices;
};

struct PyGroup
{
	int depth;
	clodBounds simplified;
	std::vector<PyCluster> clusters;
	int snapshot; // index into bake->snapshots, or -1
};

static int recordBake(void* ctx, clodGroup group, const clodCluster* clusters, size_t cluster_count);

} // namespace

struct ds_ClodBake
{
	size_t vertex_count;
	std::vector<float> orig_positions;
	std::vector<unsigned int> orig_indices;
	std::vector<PyGroup> groups;
	std::vector<std::vector<float>> snapshots;
	std::vector<diffsimp_History*> histories;
	std::vector<clodGroupRecord> records;
	float merge_previous;
	float merge_additive;
};

namespace
{

static int recordBake(void* ctx, clodGroup group, const clodCluster* clusters, size_t cluster_count)
{
	ds_ClodBake* bake = static_cast<ds_ClodBake*>(ctx);
	int id = int(bake->groups.size());

	PyGroup rec = {};
	rec.depth = group.depth;
	rec.simplified = group.simplified;
	rec.snapshot = -1;

	if (cluster_count > 0 && clusters[0].vertex_positions)
	{
		size_t stride = clusters[0].vertex_positions_stride / sizeof(float);
		std::vector<float> snap(bake->vertex_count * 3);
		for (size_t v = 0; v < bake->vertex_count; ++v)
		{
			snap[v * 3 + 0] = clusters[0].vertex_positions[v * stride + 0];
			snap[v * 3 + 1] = clusters[0].vertex_positions[v * stride + 1];
			snap[v * 3 + 2] = clusters[0].vertex_positions[v * stride + 2];
		}
		rec.snapshot = int(bake->snapshots.size());
		bake->snapshots.push_back(std::move(snap));
	}

	rec.clusters.resize(cluster_count);
	for (size_t i = 0; i < cluster_count; ++i)
	{
		rec.clusters[i].refined = clusters[i].refined;
		rec.clusters[i].indices.assign(clusters[i].indices, clusters[i].indices + clusters[i].index_count);
	}

	bake->groups.push_back(std::move(rec));
	return id;
}

static void appendClusterPacked(
    const float* pos,
    size_t vertex_count,
    const std::vector<unsigned int>& indices,
    std::vector<int>& local,
    std::vector<float>& packed,
    std::vector<unsigned int>& out)
{
	for (size_t i = 0; i + 2 < indices.size(); i += 3)
	{
		unsigned int v[3] = {indices[i], indices[i + 1], indices[i + 2]};
		if (v[0] >= vertex_count || v[1] >= vertex_count || v[2] >= vertex_count)
			continue;
		unsigned int outv[3];
		for (int k = 0; k < 3; ++k)
		{
			if (local[v[k]] < 0)
			{
				local[v[k]] = int(packed.size() / 3);
				packed.push_back(pos[v[k] * 3 + 0]);
				packed.push_back(pos[v[k] * 3 + 1]);
				packed.push_back(pos[v[k] * 3 + 2]);
			}
			outv[k] = unsigned(local[v[k]]);
		}
		out.push_back(outv[0]);
		out.push_back(outv[1]);
		out.push_back(outv[2]);
	}
}

static float groupHistoryHausdorff(
    const std::vector<float>& pre_pos,
    const std::vector<unsigned int>& pre_idx,
    const std::vector<float>& post_pos,
    const std::vector<unsigned int>& post_idx,
    size_t vertex_count)
{
	if (pre_idx.empty() || post_idx.empty())
		return 0.f;

	std::vector<float> packed;
	std::vector<unsigned int> src, dst;
	std::vector<int> local(vertex_count, -1);
	appendClusterPacked(pre_pos.data(), vertex_count, pre_idx, local, packed, src);
	local.assign(vertex_count, -1);
	appendClusterPacked(post_pos.data(), vertex_count, post_idx, local, packed, dst);
	if (src.empty() || dst.empty())
		return 0.f;

	clodMesh mesh = {};
	mesh.vertex_positions = packed.data();
	mesh.vertex_count = packed.size() / 3;
	mesh.vertex_positions_stride = sizeof(float) * 3;
	return clodSimplifyError(&mesh, src.data(), src.size(), dst.data(), dst.size());
}

static void expandGroupSphere(PyGroup& group, const float* p)
{
	float dx = p[0] - group.simplified.center[0];
	float dy = p[1] - group.simplified.center[1];
	float dz = p[2] - group.simplified.center[2];
	float dist = sqrtf(dx * dx + dy * dy + dz * dz);
	if (dist > group.simplified.radius)
		group.simplified.radius = dist;
}

} // namespace

int ds_cuda_available(void)
{
#ifdef DIFFSIMP_CUDA
	return (diffsimp_cudaAvailable() && !diffsimp_cudaEmulated()) ? 1 : 0;
#else
	return 0;
#endif
}

void ds_position_remap(
    const float* positions_xyz,
    size_t vertex_count,
    unsigned int* out_remap)
{
	if (!positions_xyz || !out_remap || vertex_count == 0)
		return;
	meshopt_generatePositionRemap(out_remap, positions_xyz, vertex_count, sizeof(float) * 3);
}

float ds_simplify_error(
    const float* pos_a_xyz,
    size_t va,
    const unsigned int* idx_a,
    size_t ia,
    const float* pos_b_xyz,
    size_t vb,
    const unsigned int* idx_b,
    size_t ib)
{
	if (!pos_a_xyz || !idx_a || ia == 0 || !pos_b_xyz || !idx_b || ib == 0)
		return 0.f;

	std::vector<float> packed;
	packed.reserve((va + vb) * 3);
	packed.insert(packed.end(), pos_a_xyz, pos_a_xyz + va * 3);
	packed.insert(packed.end(), pos_b_xyz, pos_b_xyz + vb * 3);

	std::vector<unsigned int> b_shifted(ib);
	for (size_t i = 0; i < ib; ++i)
		b_shifted[i] = idx_b[i] + unsigned(va);

	clodMesh mesh = {};
	mesh.vertex_positions = packed.data();
	mesh.vertex_count = va + vb;
	mesh.vertex_positions_stride = sizeof(float) * 3;
	return clodSimplifyError(&mesh, idx_a, ia, b_shifted.data(), ib);
}

diffsimp_History* ds_simplify(
    const float* pos_xyz,
    size_t vertex_count,
    const unsigned int* indices,
    size_t index_count,
    const unsigned char* vertex_lock_or_null,
    size_t target_vertex_count,
    size_t target_index_count,
    int snap_to_survivor,
    int use_cuda,
    float* out_pos_xyz,
    unsigned int* out_indices,
    size_t* out_index_count)
{
	if (!pos_xyz || !indices || !out_pos_xyz || !out_indices || !out_index_count || vertex_count == 0 || index_count == 0)
		return NULL;

	diffsimp_Mesh mesh = {};
	mesh.indices = indices;
	mesh.index_count = index_count;
	mesh.vertex_positions = pos_xyz;
	mesh.vertex_count = vertex_count;
	mesh.vertex_positions_stride = sizeof(float) * 3;
	mesh.vertex_lock = vertex_lock_or_null;

	diffsimp_Config cfg = diffsimp_defaultConfig(target_vertex_count);
	cfg.target_index_count = target_index_count;
	cfg.snap_to_survivor = snap_to_survivor;

	diffsimp_History* history = diffsimp_historyCreate();
	size_t out_icount = 0;

#ifdef DIFFSIMP_CUDA
	if (use_cuda && diffsimp_cudaAvailable())
		out_icount = diffsimp_simplifyCuda(out_indices, out_pos_xyz, history, &mesh, &cfg);
	else
		out_icount = diffsimp_simplify(out_indices, out_pos_xyz, history, &mesh, &cfg);
#else
	(void)use_cuda;
	out_icount = diffsimp_simplify(out_indices, out_pos_xyz, history, &mesh, &cfg);
#endif

	*out_index_count = out_icount;
	return history;
}

int ds_replay_forward(
    const diffsimp_History* history,
    const float* pos_xyz,
    size_t vertex_count,
    float* out_pos_xyz,
    unsigned int* out_indices,
    size_t* out_index_count)
{
	if (!history || !pos_xyz || !out_pos_xyz || vertex_count == 0)
		return 0;

	diffsimp_Mesh mesh = {};
	mesh.vertex_positions = pos_xyz;
	mesh.vertex_count = vertex_count;
	mesh.vertex_positions_stride = sizeof(float) * 3;
	if (!history->original_indices.empty())
	{
		mesh.indices = history->original_indices.data();
		mesh.index_count = history->original_indices.size();
	}
	if (!history->vertex_lock.empty())
		mesh.vertex_lock = history->vertex_lock.data();

	diffsimp_replayForward(out_pos_xyz, out_indices, out_index_count, history, &mesh);
	return 1;
}

void ds_backward(
    const diffsimp_History* history,
    const float* pos_xyz,
    size_t vertex_count,
    const float* g_out_xyz,
    float* g_in_xyz,
    int use_cuda)
{
	if (!history || !pos_xyz || !g_out_xyz || !g_in_xyz || vertex_count == 0)
		return;

	diffsimp_Mesh mesh = {};
	mesh.vertex_positions = pos_xyz;
	mesh.vertex_count = vertex_count;
	mesh.vertex_positions_stride = sizeof(float) * 3;
	if (!history->original_indices.empty())
	{
		mesh.indices = history->original_indices.data();
		mesh.index_count = history->original_indices.size();
	}
	if (!history->vertex_lock.empty())
		mesh.vertex_lock = history->vertex_lock.data();

#ifdef DIFFSIMP_CUDA
	if (use_cuda && diffsimp_cudaAvailable() && !diffsimp_cudaEmulated())
		diffsimp_backwardCuda(g_in_xyz, g_out_xyz, history, &mesh);
	else
		diffsimp_backwardCpu(g_in_xyz, g_out_xyz, history, &mesh);
#else
	(void)use_cuda;
	diffsimp_backwardCpu(g_in_xyz, g_out_xyz, history, &mesh);
#endif
}

void ds_history_destroy(diffsimp_History* history)
{
	if (history)
		diffsimp_historyDestroy(history);
}

size_t ds_history_pass_count(const diffsimp_History* history)
{
	return history ? diffsimp_historyPassCount(history) : 0;
}

size_t ds_history_collapse_count(const diffsimp_History* history)
{
	return history ? diffsimp_historyCollapseCount(history) : 0;
}

ds_ClodBake* ds_clod_bake_create(
    const float* pos_xyz,
    size_t vertex_count,
    const unsigned int* indices,
    size_t index_count,
    int mode,
    size_t max_triangles)
{
	if (!pos_xyz || !indices || vertex_count == 0 || index_count == 0)
		return NULL;

	ds_ClodBake* bake = new ds_ClodBake();
	bake->vertex_count = vertex_count;
	bake->orig_positions.assign(pos_xyz, pos_xyz + vertex_count * 3);
	bake->orig_indices.assign(indices, indices + index_count);

	clodMesh mesh = {};
	mesh.indices = bake->orig_indices.data();
	mesh.index_count = bake->orig_indices.size();
	mesh.vertex_count = vertex_count;
	mesh.vertex_positions = bake->orig_positions.data();
	mesh.vertex_positions_stride = sizeof(float) * 3;

	clodConfig config = clodDefaultConfig(max_triangles > 0 ? max_triangles : 128);
	bake->merge_previous = config.simplify_error_merge_previous;
	bake->merge_additive = config.simplify_error_merge_additive;

	clodDiffsimpContext diff_ctx = {};
	diff_ctx.group_histories = &bake->histories;
	if (mode == 1)
	{
		diff_ctx.snap_to_survivor = 0;
		clodUseDiffsimp(&config, &diff_ctx);
	}
	else if (mode == 2)
	{
		diff_ctx.snap_to_survivor = 1;
		clodUseDiffsimp(&config, &diff_ctx);
	}

	clodBuild(config, mesh, bake, recordBake);

	const size_t G = bake->groups.size();
	std::vector<int> depths(G);
	std::vector<float> errors(G);
	for (size_t g = 0; g < G; ++g)
	{
		depths[g] = bake->groups[g].depth;
		errors[g] = bake->groups[g].simplified.error;
	}
	bake->records.resize(G);
	clodChainBindHistories(
	    bake->records.data(),
	    depths.data(),
	    errors.data(),
	    G,
	    bake->histories.empty() ? NULL : bake->histories.data(),
	    bake->histories.size(),
	    vertex_count);

	return bake;
}

void ds_clod_bake_destroy(ds_ClodBake* bake)
{
	if (!bake)
		return;
	for (size_t i = 0; i < bake->histories.size(); ++i)
		diffsimp_historyDestroy(bake->histories[i]);
	delete bake;
}

size_t ds_clod_bake_vertex_count(const ds_ClodBake* bake)
{
	return bake ? bake->vertex_count : 0;
}

size_t ds_clod_bake_group_count(const ds_ClodBake* bake)
{
	return bake ? bake->groups.size() : 0;
}

void ds_clod_bake_group_meta(
    const ds_ClodBake* bake,
    int* depths_out,
    float* errors_out,
    float* radii_out,
    float* centers_xyz_out,
    int* has_snapshot_out,
    int* has_history_out,
    size_t* cluster_counts_out)
{
	if (!bake)
		return;
	const size_t G = bake->groups.size();
	for (size_t g = 0; g < G; ++g)
	{
		const PyGroup& grp = bake->groups[g];
		if (depths_out)
			depths_out[g] = grp.depth;
		if (errors_out)
			errors_out[g] = grp.simplified.error;
		if (radii_out)
			radii_out[g] = grp.simplified.radius;
		if (centers_xyz_out)
		{
			centers_xyz_out[g * 3 + 0] = grp.simplified.center[0];
			centers_xyz_out[g * 3 + 1] = grp.simplified.center[1];
			centers_xyz_out[g * 3 + 2] = grp.simplified.center[2];
		}
		if (has_snapshot_out)
			has_snapshot_out[g] = grp.snapshot >= 0 ? 1 : 0;
		if (has_history_out)
			has_history_out[g] = (g < bake->records.size() && bake->records[g].history) ? 1 : 0;
		if (cluster_counts_out)
			cluster_counts_out[g] = grp.clusters.size();
	}
}

size_t ds_clod_bake_group_total_indices(
    const ds_ClodBake* bake,
    size_t group_id)
{
	if (!bake || group_id >= bake->groups.size())
		return 0;
	size_t total = 0;
	for (size_t c = 0; c < bake->groups[group_id].clusters.size(); ++c)
		total += bake->groups[group_id].clusters[c].indices.size();
	return total;
}

void ds_clod_bake_group_clusters(
    const ds_ClodBake* bake,
    size_t group_id,
    int* cluster_refined_out,
    size_t* cluster_index_counts_out,
    unsigned int* flat_indices_out)
{
	if (!bake || group_id >= bake->groups.size())
		return;
	const std::vector<PyCluster>& clusters = bake->groups[group_id].clusters;
	size_t offset = 0;
	for (size_t c = 0; c < clusters.size(); ++c)
	{
		if (cluster_refined_out)
			cluster_refined_out[c] = clusters[c].refined;
		if (cluster_index_counts_out)
			cluster_index_counts_out[c] = clusters[c].indices.size();
		if (flat_indices_out && !clusters[c].indices.empty())
			std::memcpy(flat_indices_out + offset, clusters[c].indices.data(), clusters[c].indices.size() * sizeof(unsigned int));
		offset += clusters[c].indices.size();
	}
}

int ds_clod_bake_get_snapshot(
    const ds_ClodBake* bake,
    size_t group_id,
    float* out_pos_xyz)
{
	if (!bake || !out_pos_xyz || group_id >= bake->groups.size())
		return 0;
	int sid = bake->groups[group_id].snapshot;
	if (sid < 0 || size_t(sid) >= bake->snapshots.size())
	{
		std::memcpy(out_pos_xyz, bake->orig_positions.data(), bake->vertex_count * 3 * sizeof(float));
		return 0;
	}
	std::memcpy(out_pos_xyz, bake->snapshots[size_t(sid)].data(), bake->vertex_count * 3 * sizeof(float));
	return 1;
}

void ds_clod_bake_chain_replay(
    const ds_ClodBake* bake,
    const float* base_pos_xyz,
    float* out_all_snapshots_xyz,
    float* out_final_pos_xyz)
{
	if (!bake || !base_pos_xyz)
		return;
	const size_t G = bake->groups.size();
	const size_t V = bake->vertex_count;
	std::vector<float*> snap_ptrs(G, NULL);
	if (out_all_snapshots_xyz)
	{
		for (size_t g = 0; g < G; ++g)
			snap_ptrs[g] = out_all_snapshots_xyz + g * V * 3;
	}
	clodChainReplay(
	    (G && out_all_snapshots_xyz) ? snap_ptrs.data() : NULL,
	    out_final_pos_xyz,
	    base_pos_xyz,
	    G ? bake->records.data() : NULL,
	    G,
	    V);
}

void ds_clod_bake_chain_backward(
    const ds_ClodBake* bake,
    const float* base_pos_xyz,
    const float* all_snapshots_xyz,
    const size_t* active_group_ids,
    const float* g_active_snapshots_xyz,
    size_t active_count,
    const float* g_final_or_null,
    float* g_base_pos_xyz)
{
	if (!bake || !base_pos_xyz || !g_base_pos_xyz)
		return;

	const size_t G = bake->groups.size();
	const size_t V = bake->vertex_count;

	std::vector<const float*> snap_cptrs(G, NULL);
	if (all_snapshots_xyz)
	{
		for (size_t g = 0; g < G; ++g)
			snap_cptrs[g] = all_snapshots_xyz + g * V * 3;
	}

	std::vector<std::vector<float>> accum_bufs;
	std::vector<const float*> g_cptrs(G, NULL);
	std::vector<int> buf_for_group(G, -1);

	if (active_group_ids && g_active_snapshots_xyz)
	{
		for (size_t k = 0; k < active_count; ++k)
		{
			size_t g = active_group_ids[k];
			if (g >= G)
				continue;
			const float* src = g_active_snapshots_xyz + k * V * 3;
			if (buf_for_group[g] < 0)
			{
				buf_for_group[g] = int(accum_bufs.size());
				accum_bufs.emplace_back(src, src + V * 3);
			}
			else
			{
				std::vector<float>& dst = accum_bufs[size_t(buf_for_group[g])];
				for (size_t i = 0; i < V * 3; ++i)
					dst[i] += src[i];
			}
		}
		for (size_t g = 0; g < G; ++g)
		{
			if (buf_for_group[g] >= 0)
				g_cptrs[g] = accum_bufs[size_t(buf_for_group[g])].data();
		}
	}

	diffsimp_Mesh orig_mesh = {};
	orig_mesh.indices = bake->orig_indices.data();
	orig_mesh.index_count = bake->orig_indices.size();
	orig_mesh.vertex_positions = base_pos_xyz;
	orig_mesh.vertex_count = V;
	orig_mesh.vertex_positions_stride = sizeof(float) * 3;

	clodChainBackwardSnapshots(
	    g_base_pos_xyz,
	    G ? g_cptrs.data() : NULL,
	    g_final_or_null,
	    (G && all_snapshots_xyz) ? snap_cptrs.data() : NULL,
	    G ? bake->records.data() : NULL,
	    G,
	    &orig_mesh);
}

void ds_clod_bake_update_snapshots_and_errors(
    ds_ClodBake* bake,
    const float* base_pos_xyz)
{
	if (!bake || !base_pos_xyz)
		return;

	const size_t G = bake->groups.size();
	const size_t V = bake->vertex_count;
	std::vector<std::vector<float>> replayed(G, std::vector<float>(V * 3, 0.f));
	std::vector<float*> snap_ptrs(G, NULL);
	for (size_t g = 0; g < G; ++g)
		snap_ptrs[g] = replayed[g].data();

	std::vector<float> final_pos(V * 3, 0.f);
	clodChainReplay(
	    G ? snap_ptrs.data() : NULL,
	    final_pos.data(),
	    base_pos_xyz,
	    G ? bake->records.data() : NULL,
	    G,
	    V);

	for (size_t g = 0; g < G; ++g)
	{
		if (bake->groups[g].snapshot >= 0)
			bake->snapshots[size_t(bake->groups[g].snapshot)] = replayed[g];

		PyGroup& grp = bake->groups[g];
		if (grp.snapshot >= 0)
		{
			const std::vector<float>& snap = bake->snapshots[size_t(grp.snapshot)];
			for (size_t ci = 0; ci < grp.clusters.size(); ++ci)
				for (size_t k = 0; k < grp.clusters[ci].indices.size(); ++k)
				{
					unsigned int vi = grp.clusters[ci].indices[k];
					if (vi < V)
						expandGroupSphere(grp, &snap[vi * 3]);
				}
		}

		if (!(grp.simplified.error < 1e20f))
			continue;

		float children = 0.f;
		for (size_t ci = 0; ci < grp.clusters.size(); ++ci)
		{
			int refined = grp.clusters[ci].refined;
			if (refined >= 0 && size_t(refined) < G)
				children = std::max(children, bake->groups[size_t(refined)].simplified.error);
		}

		if (bake->records[g].history && grp.snapshot >= 0)
		{
			const diffsimp_History* h = bake->records[g].history;
			const std::vector<float>& pre = replayed[g];
			const std::vector<float>& post = (g + 1 < G) ? replayed[g + 1] : final_pos;
			float err = groupHistoryHausdorff(pre, h->original_indices, post, h->final_indices, V);
			grp.simplified.error = std::max(children * bake->merge_previous, err) + err * bake->merge_additive;
		}
		else if (children * bake->merge_previous > grp.simplified.error)
		{
			grp.simplified.error = children * bake->merge_previous;
		}
	}
}
