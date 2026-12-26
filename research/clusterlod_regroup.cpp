// Research baker: stock clodBuild with an optional depth-0 regrouping hook.
#define CLUSTERLOD_IMPLEMENTATION
#include "meshoptimizer.h"
#include "clusterlod.h"
#include "clusterlod_regroup.h"

#include <float.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <map>
#include <queue>
#include <set>
#include <utility>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace
{

static const int kMinGroup = 4;
static const int kMaxGroupPad = 8; // partition_size + pad

struct RecordCtx
{
	LodBake* bake;
	int next_group;
};

static int recordGroup(void* ctx, clodGroup group, const clodCluster* clusters, size_t cluster_count)
{
	RecordCtx* rec = (RecordCtx*)ctx;
	LodBake* bake = rec->bake;
	int id = int(bake->groups.size());

	LodGroup out = {};
	out.depth = group.depth;
	out.simplified = group.simplified;
	out.snapshot = -1;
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
		out.snapshot = int(bake->snapshots.size());
		bake->snapshots.push_back(snap);
	}

	out.clusters.resize(cluster_count);
	for (size_t i = 0; i < cluster_count; ++i)
	{
		out.clusters[i].refined = clusters[i].refined;
		out.clusters[i].group = id;
		out.clusters[i].indices.assign(clusters[i].indices, clusters[i].indices + clusters[i].index_count);
		out.clusters[i].stable_id = 0;
	}
	bake->groups.push_back(out);
	return id;
}

static unsigned long long mix64(unsigned long long x)
{
	x ^= x >> 30;
	x *= 0xbf58476d1ce4e5b9ull;
	x ^= x >> 27;
	x *= 0x94d049bb133111ebull;
	x ^= x >> 31;
	return x;
}

static unsigned long long faceHash(unsigned int a, unsigned int b, unsigned int c)
{
	if (a > b)
		std::swap(a, b);
	if (b > c)
		std::swap(b, c);
	if (a > b)
		std::swap(a, b);
	unsigned long long h = mix64((unsigned long long)a + 0x9e3779b97f4a7c15ull);
	h = mix64(h ^ ((unsigned long long)b << 1));
	h = mix64(h ^ ((unsigned long long)c << 2));
	return h;
}

static unsigned long long clusterStableId(const unsigned int* indices, size_t index_count)
{
	std::vector<unsigned long long> faces;
	faces.reserve(index_count / 3);
	for (size_t i = 0; i + 2 < index_count; i += 3)
		faces.push_back(faceHash(indices[i], indices[i + 1], indices[i + 2]));
	std::sort(faces.begin(), faces.end());
	unsigned long long h = 0x243f6a8885a308d3ull;
	for (size_t i = 0; i < faces.size(); ++i)
		h = mix64(h ^ faces[i] ^ (unsigned long long)(i + 1) * 0x9e3779b97f4a7c15ull);
	return h ? h : 1;
}

static void assignDepth0Ids(LodBake& bake)
{
	bake.depth0_ids.clear();
	bake.depth0_group.clear();
	bake.depth0_group_count = 0;
	for (size_t g = 0; g < bake.groups.size(); ++g)
	{
		if (bake.groups[g].depth != 0)
			continue;
		bake.depth0_group_count++;
		for (size_t c = 0; c < bake.groups[g].clusters.size(); ++c)
		{
			LodCluster& cl = bake.groups[g].clusters[c];
			cl.stable_id = clusterStableId(cl.indices.data(), cl.indices.size());
			bake.depth0_ids.push_back(cl.stable_id);
			bake.depth0_group.push_back(int(g));
		}
	}
}

static clodMesh makeMesh(const MeshInput& in)
{
	clodMesh mesh = {};
	mesh.indices = in.indices.data();
	mesh.index_count = in.indices.size();
	mesh.vertex_count = in.positions.size() / 3;
	mesh.vertex_positions = in.positions.data();
	mesh.vertex_positions_stride = sizeof(float) * 3;
	return mesh;
}

static bool connectedAfter(const std::vector<std::vector<int>>& adj, const std::vector<int>& members)
{
	if (members.empty())
		return false;
	std::set<int> want(members.begin(), members.end());
	std::queue<int> q;
	std::set<int> seen;
	q.push(members[0]);
	seen.insert(members[0]);
	while (!q.empty())
	{
		int u = q.front();
		q.pop();
		for (size_t i = 0; i < adj[size_t(u)].size(); ++i)
		{
			int v = adj[size_t(u)][i];
			if (!want.count(v) || seen.count(v))
				continue;
			seen.insert(v);
			q.push(v);
		}
	}
	return seen.size() == want.size();
}

struct Depth0Graph
{
	std::vector<unsigned long long> ids;
	std::vector<int> group;
	std::vector<std::vector<int>> adj;
	std::vector<std::map<int, int>> shared; // neighbor -> shared welded edges
	int group_count;
	int max_group;
};

static bool buildDepth0Graph(const MeshInput& mesh, const LodBake& depth0, const clodConfig& config, Depth0Graph* g, std::string* error)
{
	g->ids = depth0.depth0_ids;
	g->group = depth0.depth0_group;
	g->group_count = depth0.depth0_group_count;
	g->max_group = int(config.partition_size) + kMaxGroupPad;
	size_t n = g->ids.size();
	if (n == 0 || g->group.size() != n)
	{
		if (error)
			*error = "empty depth-0 partition";
		return false;
	}

	std::vector<std::vector<unsigned int>> faces(n);
	std::map<unsigned long long, int> id_to_index;
	size_t cursor = 0;
	for (size_t gi = 0; gi < depth0.groups.size(); ++gi)
	{
		if (depth0.groups[gi].depth != 0)
			continue;
		for (size_t c = 0; c < depth0.groups[gi].clusters.size(); ++c)
		{
			faces[cursor] = depth0.groups[gi].clusters[c].indices;
			if (id_to_index.count(g->ids[cursor]))
			{
				if (error)
					*error = "duplicate stable cluster id";
				return false;
			}
			id_to_index[g->ids[cursor]] = int(cursor);
			cursor++;
		}
	}

	std::vector<unsigned int> remap(mesh.positions.size() / 3);
	meshopt_generatePositionRemap(remap.data(), mesh.positions.data(), remap.size(), sizeof(float) * 3);

	std::map<std::pair<unsigned int, unsigned int>, std::vector<int>> edge_clusters;
	for (size_t i = 0; i < n; ++i)
	{
		for (size_t t = 0; t + 2 < faces[i].size(); t += 3)
		{
			unsigned int v[3] = {remap[faces[i][t]], remap[faces[i][t + 1]], remap[faces[i][t + 2]]};
			for (int e = 0; e < 3; ++e)
			{
				unsigned int a = v[e], b = v[(e + 1) % 3];
				if (a > b)
					std::swap(a, b);
				edge_clusters[std::make_pair(a, b)].push_back(int(i));
			}
		}
	}

	g->adj.assign(n, {});
	g->shared.assign(n, {});
	for (const auto& kv : edge_clusters)
	{
		const std::vector<int>& cs = kv.second;
		for (size_t i = 0; i < cs.size(); ++i)
			for (size_t j = i + 1; j < cs.size(); ++j)
			{
				int a = cs[i], b = cs[j];
				if (a == b)
					continue;
				g->shared[size_t(a)][b]++;
				g->shared[size_t(b)][a]++;
			}
	}
	for (size_t i = 0; i < n; ++i)
		for (const auto& nb : g->shared[i])
			g->adj[i].push_back(nb.first);
	return true;
}

static int uniqueLocks(const MeshInput& mesh, const LodBake& depth0, const std::vector<int>& group_of)
{
	std::vector<unsigned int> remap(mesh.positions.size() / 3);
	meshopt_generatePositionRemap(remap.data(), mesh.positions.data(), remap.size(), sizeof(float) * 3);
	std::map<unsigned int, std::set<int>> owners;
	size_t cursor = 0;
	for (size_t gi = 0; gi < depth0.groups.size(); ++gi)
	{
		if (depth0.groups[gi].depth != 0)
			continue;
		for (size_t c = 0; c < depth0.groups[gi].clusters.size(); ++c, ++cursor)
		{
			const auto& idx = depth0.groups[gi].clusters[c].indices;
			for (size_t k = 0; k < idx.size(); ++k)
				owners[remap[idx[k]]].insert(group_of[cursor]);
		}
	}
	int locks = 0;
	for (const auto& kv : owners)
		if (kv.second.size() > 1)
			locks++;
	return locks;
}

static void groupsFromAssignment(const std::vector<int>& group_of, int group_count, std::vector<std::vector<int>>& groups)
{
	groups.assign(size_t(group_count), {});
	for (size_t i = 0; i < group_of.size(); ++i)
	{
		int g = group_of[i];
		if (g >= 0 && g < group_count)
			groups[size_t(g)].push_back(int(i));
	}
}

static bool assignmentLegal(const Depth0Graph& g, const std::vector<int>& group_of, std::string* error)
{
	std::vector<std::vector<int>> groups;
	groupsFromAssignment(group_of, g.group_count, groups);
	for (int i = 0; i < g.group_count; ++i)
	{
		int sz = int(groups[size_t(i)].size());
		if (sz < kMinGroup)
		{
			if (error)
				*error = "group below size floor";
			return false;
		}
		if (sz > g.max_group)
		{
			if (error)
				*error = "group above size cap";
			return false;
		}
		if (!connectedAfter(g.adj, groups[size_t(i)]))
		{
			if (error)
				*error = "group disconnected";
			return false;
		}
	}
	return true;
}

} // namespace

LodBake regroupBakeStock(const MeshInput& mesh, const clodConfig& config)
{
	LodBake bake = {};
	bake.vertex_count = mesh.positions.size() / 3;
	bake.depth0_group_count = 0;
	RecordCtx ctx = {&bake, 0};
	clodBuild(config, makeMesh(mesh), &ctx, recordGroup);
	assignDepth0Ids(bake);
	return bake;
}

bool regroupCaptureDepth0(const MeshInput& mesh, const clodConfig& config, LodBake* out, std::string* error)
{
	*out = regroupBakeStock(mesh, config);
	if (out->depth0_ids.empty())
	{
		if (error)
			*error = "no depth-0 clusters";
		return false;
	}
	return true;
}

bool regroupApplyEdits(const LodBake& depth0, const std::vector<RegroupEdit>& edits, std::vector<int>* group_of, std::string* error)
{
	std::map<unsigned long long, size_t> id_to_index;
	for (size_t i = 0; i < depth0.depth0_ids.size(); ++i)
		id_to_index[depth0.depth0_ids[i]] = i;
	group_of->assign(depth0.depth0_group.begin(), depth0.depth0_group.end());

	for (size_t e = 0; e < edits.size(); ++e)
	{
		const RegroupEdit& edit = edits[e];
		auto ia = id_to_index.find(edit.a);
		if (ia == id_to_index.end())
		{
			if (error)
				*error = "edit references unknown cluster";
			return false;
		}
		if (edit.kind == RegroupSwap)
		{
			auto ib = id_to_index.find(edit.b);
			if (ib == id_to_index.end())
			{
				if (error)
					*error = "swap references unknown cluster";
				return false;
			}
			std::swap((*group_of)[ia->second], (*group_of)[ib->second]);
		}
		else if (edit.kind == RegroupTransfer)
		{
			if (edit.dest_group < 0 || edit.dest_group >= depth0.depth0_group_count)
			{
				if (error)
					*error = "transfer dest out of range";
				return false;
			}
			(*group_of)[ia->second] = edit.dest_group;
		}
		else
		{
			if (error)
				*error = "unknown edit kind";
			return false;
		}
	}
	return true;
}

std::vector<LegalMove> regroupEnumerateMoves(const MeshInput& mesh, const clodConfig& config, const LodBake& depth0)
{
	std::vector<LegalMove> moves;
	Depth0Graph graph;
	std::string err;
	if (!buildDepth0Graph(mesh, depth0, config, &graph, &err))
		return moves;

	int base_locks = uniqueLocks(mesh, depth0, graph.group);
	std::map<unsigned long long, size_t> id_to_index;
	for (size_t i = 0; i < graph.ids.size(); ++i)
		id_to_index[graph.ids[i]] = i;

	auto tryMove = [&](const RegroupEdit& edit, int shared, int ga, int gb) {
		std::vector<int> assigned;
		std::string why;
		if (!regroupApplyEdits(depth0, std::vector<RegroupEdit>(1, edit), &assigned, &why))
			return;
		if (!assignmentLegal(graph, assigned, &why))
			return;
		LegalMove m = {};
		m.edit = edit;
		m.group_a = ga;
		m.group_b = gb;
		m.shared_edges = shared;
		int locks = uniqueLocks(mesh, depth0, assigned);
		m.lock_delta = locks - base_locks;
		m.lock_fraction_delta = double(locks - base_locks);
		m.size_a = 0;
		m.size_b = 0;
		for (size_t i = 0; i < assigned.size(); ++i)
		{
			if (assigned[i] == ga)
				m.size_a++;
			if (assigned[i] == gb)
				m.size_b++;
		}
		char buf[128];
		if (edit.kind == RegroupSwap)
			snprintf(buf, sizeof(buf), "swap:%llx:%llx", (unsigned long long)edit.a, (unsigned long long)edit.b);
		else
			snprintf(buf, sizeof(buf), "xfer:%llx:%d", (unsigned long long)edit.a, edit.dest_group);
		m.key = buf;
		moves.push_back(m);
	};

	for (size_t i = 0; i < graph.ids.size(); ++i)
	{
		int gi = graph.group[i];
		for (const auto& nb : graph.shared[i])
		{
			size_t j = size_t(nb.first);
			int gj = graph.group[j];
			if (gi == gj)
				continue;
			if (graph.ids[i] > graph.ids[j] && gi < gj)
			{
				RegroupEdit sw = {};
				sw.kind = RegroupSwap;
				sw.a = graph.ids[i];
				sw.b = graph.ids[j];
				tryMove(sw, nb.second, gi, gj);
			}
			else if (graph.ids[i] < graph.ids[j])
			{
				RegroupEdit sw = {};
				sw.kind = RegroupSwap;
				sw.a = graph.ids[i];
				sw.b = graph.ids[j];
				tryMove(sw, nb.second, gi, gj);
			}

			RegroupEdit xf = {};
			xf.kind = RegroupTransfer;
			xf.a = graph.ids[i];
			xf.dest_group = gj;
			tryMove(xf, nb.second, gi, gj);
		}
	}

	std::sort(moves.begin(), moves.end(), [](const LegalMove& a, const LegalMove& b) { return a.key < b.key; });
	moves.erase(std::unique(moves.begin(), moves.end(), [](const LegalMove& a, const LegalMove& b) { return a.key == b.key; }), moves.end());
	return moves;
}

static LodBake bakeAssignedGroups(const MeshInput& mesh, const clodConfig& config, const LodBake& depth0, const std::vector<int>& group_of, std::string* error)
{
	using namespace clod;

	LodBake bake = {};
	bake.vertex_count = mesh.positions.size() / 3;
	RecordCtx rec = {&bake, 0};

	clodMesh in_mesh = makeMesh(mesh);
	std::vector<float> work_positions;
	clodMesh build_mesh = in_mesh;
	const float* out_positions = NULL;
	size_t out_stride = 0;
	if (config.simplify)
	{
		size_t in_stride = in_mesh.vertex_positions_stride / sizeof(float);
		work_positions.resize(in_mesh.vertex_count * 3);
		for (size_t v = 0; v < in_mesh.vertex_count; ++v)
		{
			const float* in = &in_mesh.vertex_positions[v * in_stride];
			work_positions[v * 3 + 0] = in[0];
			work_positions[v * 3 + 1] = in[1];
			work_positions[v * 3 + 2] = in[2];
		}
		build_mesh.vertex_positions = work_positions.data();
		build_mesh.vertex_positions_stride = sizeof(float) * 3;
		out_positions = work_positions.data();
		out_stride = build_mesh.vertex_positions_stride;
	}

	std::vector<unsigned char> locks(build_mesh.vertex_count);
	std::vector<unsigned int> remap(build_mesh.vertex_count);
	meshopt_generatePositionRemap(&remap[0], build_mesh.vertex_positions, build_mesh.vertex_count, build_mesh.vertex_positions_stride);

	std::vector<float> dilate_offsets(config.simplify_dilate_borders ? build_mesh.vertex_count * 4 : 0);
	std::vector<unsigned long long> dilate_table;

	std::vector<unsigned int> cluster_indices;
	std::vector<Cluster> clusters;
	clusterize(clusters, cluster_indices, config, build_mesh, build_mesh.indices, build_mesh.index_count);
	for (Cluster& cluster : clusters)
		cluster.bounds = boundsCompute(build_mesh, cluster_indices.data() + cluster.index_offset, cluster.index_count, 0.f);

	std::vector<Cluster> pending;
	std::vector<unsigned int> pending_indices;
	pending.reserve(clusters.size());
	pending_indices.reserve(size_t(cluster_indices.size() * config.simplify_threshold));
	std::vector<unsigned int> merged, simplified;
	merged.reserve((config.partition_size + config.partition_size / 3) * config.max_triangles * 3);

	int depth = 0;
	while (clusters.size() > 1)
	{
		std::vector<unsigned int> group_offsets = partition(clusters, config, build_mesh, cluster_indices, remap);

		if (depth == 0)
		{
			std::vector<unsigned long long> ids(clusters.size());
			std::map<unsigned long long, size_t> id_to_src;
			for (size_t i = 0; i < clusters.size(); ++i)
			{
				ids[i] = clusterStableId(cluster_indices.data() + clusters[i].index_offset, clusters[i].index_count);
				id_to_src[ids[i]] = i;
			}
			if (ids.size() != group_of.size())
			{
				if (error)
					*error = "depth-0 cluster count changed between capture and edited bake";
				return {};
			}

			int group_count = depth0.depth0_group_count;
			std::vector<unsigned int> counts(size_t(group_count), 0);
			std::vector<int> cluster_group(clusters.size(), -1);
			for (size_t i = 0; i < depth0.depth0_ids.size(); ++i)
			{
				auto it = id_to_src.find(depth0.depth0_ids[i]);
				if (it == id_to_src.end())
				{
					if (error)
						*error = "stable id missing in edited bake";
					return {};
				}
				cluster_group[it->second] = group_of[i];
				counts[size_t(group_of[i])]++;
			}
			for (size_t i = 0; i < cluster_group.size(); ++i)
			{
				if (cluster_group[i] < 0)
				{
					if (error)
						*error = "unassigned depth-0 cluster";
					return {};
				}
			}

			group_offsets.assign(size_t(group_count) + 1, 0);
			for (int g = 0; g < group_count; ++g)
				group_offsets[size_t(g) + 1] = group_offsets[size_t(g)] + counts[size_t(g)];
			std::vector<unsigned int> write = group_offsets;
			std::vector<Cluster> reordered(clusters.size());
			for (size_t i = 0; i < clusters.size(); ++i)
				reordered[write[size_t(cluster_group[i])]++] = clusters[i];
			clusters.swap(reordered);
		}

		pending.clear();
		pending_indices.clear();
		lockBoundary(locks, clusters.data(), group_offsets.data(), group_offsets.size() - 1, cluster_indices, remap, build_mesh.vertex_lock);

		for (size_t i = 0; i + 1 < group_offsets.size(); ++i)
		{
			const Cluster* group = clusters.data() + group_offsets[i];
			size_t group_size = group_offsets[i + 1] - group_offsets[i];

			merged.clear();
			for (size_t j = 0; j < group_size; ++j)
				merged.insert(merged.end(), cluster_indices.begin() + group[j].index_offset, cluster_indices.begin() + group[j].index_offset + group[j].index_count);

			size_t target_size = size_t((merged.size() / 3) * config.simplify_ratio) * 3;
			clodBounds bounds = boundsMerge(&group[0].bounds, group_size, sizeof(Cluster));

			float err = 0.f;
			std::vector<float> positions_before;
			if (config.simplify)
				positions_before = work_positions;

			simplify(simplified, config, build_mesh, merged, locks, target_size, &err);

			if (config.simplify)
			{
				clodMesh before_mesh = build_mesh;
				before_mesh.vertex_positions = positions_before.data();
				err = std::max(err, clodSimplifyErrorMeshes(&before_mesh, merged.data(), merged.size(), &build_mesh, simplified.data(), simplified.size()));
				applyEdgeLimit(&err, config, before_mesh, merged);
			}
			const float* emit_positions = out_positions;
			size_t emit_stride = out_stride;
			if (config.simplify && !positions_before.empty())
			{
				emit_positions = positions_before.data();
				emit_stride = out_stride;
			}

			if (simplified.size() > merged.size() * config.simplify_threshold)
			{
				bounds.error = FLT_MAX;
				outputGroup(config, build_mesh, group, group_size, cluster_indices, bounds, depth, emit_positions, emit_stride, &rec, recordGroup);
				if (config.simplify && !positions_before.empty())
				{
					work_positions = positions_before;
					build_mesh.vertex_positions = work_positions.data();
					out_positions = work_positions.data();
				}
				continue;
			}

			bounds.error = std::max(bounds.error * config.simplify_error_merge_previous, err) + err * config.simplify_error_merge_additive;
			int refined = outputGroup(config, build_mesh, group, group_size, cluster_indices, bounds, depth, emit_positions, emit_stride, &rec, recordGroup);

			if (config.simplify_dilate_borders)
				dilateBorders(build_mesh, merged, simplified, locks, remap, bounds, dilate_offsets, dilate_table);

			size_t cluster_offset = pending.size();
			clusterize(pending, pending_indices, config, build_mesh, simplified.data(), simplified.size(), refined);
			for (size_t j = cluster_offset; j < pending.size(); ++j)
				pending[j].bounds = bounds;
		}

		clusters.swap(pending);
		cluster_indices.swap(pending_indices);
		depth++;
	}

	if (clusters.size())
	{
		const Cluster& cluster = clusters[0];
		clodBounds bounds = cluster.bounds;
		bounds.error = FLT_MAX;
		outputGroup(config, build_mesh, clusters.data(), clusters.size(), cluster_indices, bounds, depth, out_positions, out_stride, &rec, recordGroup);
	}

	assignDepth0Ids(bake);
	return bake;
}

LodBake regroupBakeCapturedPartition(const MeshInput& mesh, const clodConfig& config, const LodBake& depth0, const std::vector<int>& group_of, std::string* error)
{
	if (group_of.size() != depth0.depth0_ids.size())
	{
		if (error)
			*error = "partition assignment size mismatch";
		return {};
	}
	int group_count = 0;
	for (int g : group_of)
	{
		if (g < 0)
		{
			if (error)
				*error = "negative partition id";
			return {};
		}
		group_count = std::max(group_count, g + 1);
	}
	std::vector<int> counts(size_t(group_count), 0);
	for (int g : group_of)
		counts[size_t(g)]++;
	for (int g = 0; g < group_count; ++g)
	{
		if (counts[size_t(g)] == 0)
		{
			if (error)
				*error = "empty constructed group";
			return {};
		}
	}
	LodBake bake = bakeAssignedGroups(mesh, config, depth0, group_of, error);
	bake.depth0_group_count = group_count;
	return bake;
}

LodBake regroupBakePartition(const MeshInput& mesh, const clodConfig& config, const std::vector<int>& group_of, std::string* error)
{
	LodBake depth0;
	if (!regroupCaptureDepth0(mesh, config, &depth0, error))
		return {};
	return regroupBakeCapturedPartition(mesh, config, depth0, group_of, error);
}

LodBake regroupBakeAssigned(const MeshInput& mesh, const clodConfig& config, const std::vector<int>& group_of, std::string* error)
{
	LodBake depth0;
	if (!regroupCaptureDepth0(mesh, config, &depth0, error))
		return {};
	Depth0Graph graph;
	if (!buildDepth0Graph(mesh, depth0, config, &graph, error))
		return {};
	if (!assignmentLegal(graph, group_of, error))
		return {};
	return bakeAssignedGroups(mesh, config, depth0, group_of, error);
}

LodBake regroupBakeEdited(const MeshInput& mesh, const clodConfig& config, const std::vector<RegroupEdit>& edits, std::string* error)
{
	if (edits.empty())
		return regroupBakeStock(mesh, config);

	LodBake depth0;
	if (!regroupCaptureDepth0(mesh, config, &depth0, error))
		return {};

	Depth0Graph graph;
	if (!buildDepth0Graph(mesh, depth0, config, &graph, error))
		return {};

	std::vector<int> group_of;
	if (!regroupApplyEdits(depth0, edits, &group_of, error))
		return {};
	if (!assignmentLegal(graph, group_of, error))
		return {};
	return bakeAssignedGroups(mesh, config, depth0, group_of, error);
}

static bool clusterizeDepth0(const MeshInput& mesh, const clodConfig& config, std::vector<clod::Cluster>& clusters, std::vector<unsigned int>& cluster_indices, std::vector<unsigned int>& remap, std::string* error)
{
	using namespace clod;
	clodMesh build_mesh = makeMesh(mesh);
	clusterize(clusters, cluster_indices, config, build_mesh, build_mesh.indices, build_mesh.index_count);
	for (Cluster& cluster : clusters)
		cluster.bounds = boundsCompute(build_mesh, cluster_indices.data() + cluster.index_offset, cluster.index_count, 0.f);
	remap.resize(build_mesh.vertex_count);
	meshopt_generatePositionRemap(remap.data(), build_mesh.vertex_positions, build_mesh.vertex_count, build_mesh.vertex_positions_stride);
	if (clusters.empty())
	{
		if (error)
			*error = "depth-0 clusterize produced no clusters";
		return false;
	}
	return true;
}

static bool reorderDepth0(const LodBake& depth0, const std::vector<int>& group_of, std::vector<clod::Cluster>& clusters, const std::vector<unsigned int>& cluster_indices, std::vector<unsigned int>& group_offsets, std::string* error)
{
	std::map<unsigned long long, size_t> id_to_src;
	for (size_t i = 0; i < clusters.size(); ++i)
		id_to_src[clusterStableId(cluster_indices.data() + clusters[i].index_offset, clusters[i].index_count)] = i;
	if (clusters.size() != group_of.size() || clusters.size() != depth0.depth0_ids.size())
	{
		if (error)
			*error = "depth-0 cluster count changed between capture and dry-run";
		return false;
	}
	int group_count = depth0.depth0_group_count;
	std::vector<unsigned int> counts(size_t(group_count), 0);
	std::vector<int> cluster_group(clusters.size(), -1);
	for (size_t i = 0; i < depth0.depth0_ids.size(); ++i)
	{
		auto it = id_to_src.find(depth0.depth0_ids[i]);
		if (it == id_to_src.end())
		{
			if (error)
				*error = "stable id missing in dry-run";
			return false;
		}
		cluster_group[it->second] = group_of[i];
		counts[size_t(group_of[i])]++;
	}
	group_offsets.assign(size_t(group_count) + 1, 0);
	for (int g = 0; g < group_count; ++g)
		group_offsets[size_t(g) + 1] = group_offsets[size_t(g)] + counts[size_t(g)];
	std::vector<unsigned int> write = group_offsets;
	std::vector<clod::Cluster> reordered(clusters.size());
	for (size_t i = 0; i < clusters.size(); ++i)
	{
		if (cluster_group[i] < 0)
		{
			if (error)
				*error = "unassigned depth-0 cluster";
			return false;
		}
		reordered[write[size_t(cluster_group[i])]++] = clusters[i];
	}
	clusters.swap(reordered);
	return true;
}

bool regroupDryRunDepth0(const MeshInput& mesh, const clodConfig& config, const LodBake& depth0, const std::vector<int>& group_of, const Depth0DryResult* stock, Depth0DryResult* out, std::string* error)
{
	using namespace clod;
	*out = {};
	std::vector<Cluster> clusters;
	std::vector<unsigned int> cluster_indices;
	std::vector<unsigned int> remap;
	if (!clusterizeDepth0(mesh, config, clusters, cluster_indices, remap, error))
		return false;
	std::vector<unsigned int> group_offsets;
	if (!reorderDepth0(depth0, group_of, clusters, cluster_indices, group_offsets, error))
		return false;

	clodMesh build_mesh = makeMesh(mesh);
	std::vector<unsigned char> locks(build_mesh.vertex_count);
	lockBoundary(locks, clusters.data(), group_offsets.data(), group_offsets.size() - 1, cluster_indices, remap, build_mesh.vertex_lock);

	int group_count = depth0.depth0_group_count;
	out->groups.resize(size_t(group_count));
	std::vector<std::vector<unsigned int>> group_vertices;
	group_vertices.resize(size_t(group_count));
	std::vector<unsigned int> merged, simplified;
	for (int g = 0; g < group_count; ++g)
	{
		const Cluster* group = clusters.data() + group_offsets[size_t(g)];
		size_t group_size = group_offsets[size_t(g) + 1] - group_offsets[size_t(g)];
		merged.clear();
		std::set<unsigned int> verts;
		for (size_t j = 0; j < group_size; ++j)
		{
			merged.insert(merged.end(), cluster_indices.begin() + group[j].index_offset, cluster_indices.begin() + group[j].index_offset + group[j].index_count);
			for (size_t k = 0; k < group[j].index_count; ++k)
				verts.insert(remap[cluster_indices[group[j].index_offset + k]]);
		}
		group_vertices[size_t(g)].assign(verts.begin(), verts.end());
		size_t target_size = size_t((merged.size() / 3) * config.simplify_ratio) * 3;
		clodBounds bounds = boundsMerge(&group[0].bounds, group_size, sizeof(Cluster));
		float err = 0.f;
		simplify(simplified, config, build_mesh, merged, locks, target_size, &err);
		Depth0GroupDry row = {};
		row.group = g;
		row.input_tris = int(merged.size() / 3);
		row.output_tris = int(simplified.size() / 3);
		row.terminal = simplified.size() > merged.size() * config.simplify_threshold ? 1 : 0;
		if (row.terminal)
		{
			bounds.error = FLT_MAX;
			row.output_tris = row.input_tris;
		}
		else
			bounds.error = std::max(bounds.error * config.simplify_error_merge_previous, err) + err * config.simplify_error_merge_additive;
		row.center[0] = bounds.center[0];
		row.center[1] = bounds.center[1];
		row.center[2] = bounds.center[2];
		row.radius = bounds.radius;
		row.error = bounds.error;
		out->groups[size_t(g)] = row;
	}

	out->lock_count = 0;
	for (size_t i = 0; i < locks.size(); ++i)
		if (locks[i] & 1)
			out->lock_count++;

	std::vector<char> changed(size_t(group_count), 0);
	if (stock && stock->groups.size() == out->groups.size())
	{
		for (size_t i = 0; i < group_of.size(); ++i)
			if (group_of[i] != depth0.depth0_group[i])
			{
				changed[size_t(group_of[i])] = 1;
				changed[size_t(depth0.depth0_group[i])] = 1;
			}
		std::vector<char> locked_touch(size_t(group_count), 0);
		for (int g = 0; g < group_count; ++g)
		{
			if (!changed[size_t(g)])
				continue;
			for (unsigned int v : group_vertices[size_t(g)])
				if (v < locks.size() && (locks[v] & 1))
					locked_touch[size_t(g)] = 1;
		}
		for (int g = 0; g < group_count; ++g)
		{
			if (changed[size_t(g)])
				continue;
			bool neighbor = false;
			for (unsigned int v : group_vertices[size_t(g)])
			{
				if (v >= locks.size() || !(locks[v] & 1))
					continue;
				for (int h = 0; h < group_count; ++h)
				{
					if (!changed[size_t(h)])
						continue;
					if (std::binary_search(group_vertices[size_t(h)].begin(), group_vertices[size_t(h)].end(), v))
					{
						neighbor = true;
						break;
					}
				}
				if (neighbor)
					break;
			}
			if (neighbor)
				changed[size_t(g)] = 1;
		}
	}
	else
	{
		for (int g = 0; g < group_count; ++g)
			changed[size_t(g)] = 1;
	}
	for (int g = 0; g < group_count; ++g)
		if (changed[size_t(g)])
			out->affected.push_back(g);
	return true;
}

namespace
{

struct BuildCluster
{
	unsigned long long id;
	int tris;
	float center[3];
	float radius;
	std::vector<unsigned int> indices;
	std::vector<int> adj;
	std::map<int, int> shared;
};

static double buildNowSec()
{
	using clock = std::chrono::steady_clock;
	static const auto t0 = clock::now();
	return std::chrono::duration<double>(clock::now() - t0).count();
}

static void buildMeshBounds(const MeshInput& mesh, float center[3], float& radius)
{
	float minx = mesh.positions[0], maxx = mesh.positions[0];
	float miny = mesh.positions[1], maxy = mesh.positions[1];
	float minz = mesh.positions[2], maxz = mesh.positions[2];
	for (size_t i = 0; i + 2 < mesh.positions.size(); i += 3)
	{
		minx = std::min(minx, mesh.positions[i]);
		maxx = std::max(maxx, mesh.positions[i]);
		miny = std::min(miny, mesh.positions[i + 1]);
		maxy = std::max(maxy, mesh.positions[i + 1]);
		minz = std::min(minz, mesh.positions[i + 2]);
		maxz = std::max(maxz, mesh.positions[i + 2]);
	}
	center[0] = (minx + maxx) * 0.5f;
	center[1] = (miny + maxy) * 0.5f;
	center[2] = (minz + maxz) * 0.5f;
	float dx = maxx - minx, dy = maxy - miny, dz = maxz - minz;
	radius = 0.5f * sqrtf(dx * dx + dy * dy + dz * dz);
	if (radius <= 1e-8f)
		radius = 1.f;
}

static void buildDirs(float dirs[12][3])
{
	float t = (1.f + sqrtf(5.f)) * 0.5f;
	float raw[12][3] = {{0, 1, t}, {0, 1, -t}, {0, -1, t}, {0, -1, -t}, {1, t, 0}, {1, -t, 0}, {-1, t, 0}, {-1, -t, 0}, {t, 0, 1}, {t, 0, -1}, {-t, 0, 1}, {-t, 0, -1}};
	for (int i = 0; i < 12; ++i)
	{
		float l = sqrtf(raw[i][0] * raw[i][0] + raw[i][1] * raw[i][1] + raw[i][2] * raw[i][2]);
		dirs[i][0] = raw[i][0] / l;
		dirs[i][1] = raw[i][1] / l;
		dirs[i][2] = raw[i][2] / l;
	}
}

static float buildBoundsError(const clodBounds& bounds, float cx, float cy, float cz, float proj, float znear)
{
	float dx = bounds.center[0] - cx, dy = bounds.center[1] - cy, dz = bounds.center[2] - cz;
	float d = sqrtf(dx * dx + dy * dy + dz * dz) - bounds.radius;
	return bounds.error / (d > znear ? d : znear) * (proj * 0.5f);
}

static bool collectBuildClusters(const MeshInput& mesh, const LodBake& depth0, std::vector<BuildCluster>& clusters, std::string* error)
{
	clusters.assign(depth0.depth0_ids.size(), {});
	size_t cursor = 0;
	for (size_t g = 0; g < depth0.groups.size(); ++g)
	{
		if (depth0.groups[g].depth != 0)
			continue;
		for (size_t c = 0; c < depth0.groups[g].clusters.size(); ++c, ++cursor)
		{
			if (cursor >= clusters.size())
			{
				if (error)
					*error = "depth-0 cluster count mismatch";
				return false;
			}
			BuildCluster& out = clusters[cursor];
			out.id = depth0.depth0_ids[cursor];
			out.indices = depth0.groups[g].clusters[c].indices;
			out.tris = int(out.indices.size() / 3);
			meshopt_Bounds b = meshopt_computeClusterBounds(out.indices.data(), out.indices.size(), mesh.positions.data(), mesh.positions.size() / 3, sizeof(float) * 3);
			out.center[0] = b.center[0];
			out.center[1] = b.center[1];
			out.center[2] = b.center[2];
			out.radius = b.radius;
		}
	}
	if (cursor != clusters.size())
	{
		if (error)
			*error = "depth-0 cluster walk mismatch";
		return false;
	}

	std::vector<unsigned int> remap(mesh.positions.size() / 3);
	meshopt_generatePositionRemap(remap.data(), mesh.positions.data(), remap.size(), sizeof(float) * 3);
	std::map<std::pair<unsigned int, unsigned int>, std::vector<int>> edge_clusters;
	for (size_t i = 0; i < clusters.size(); ++i)
	{
		for (size_t t = 0; t + 2 < clusters[i].indices.size(); t += 3)
		{
			unsigned int v[3] = {remap[clusters[i].indices[t]], remap[clusters[i].indices[t + 1]], remap[clusters[i].indices[t + 2]]};
			for (int e = 0; e < 3; ++e)
			{
				unsigned int a = v[e], b = v[(e + 1) % 3];
				if (a > b)
					std::swap(a, b);
				edge_clusters[std::make_pair(a, b)].push_back(int(i));
			}
		}
	}
	for (const auto& kv : edge_clusters)
	{
		const std::vector<int>& cs = kv.second;
		for (size_t i = 0; i < cs.size(); ++i)
			for (size_t j = i + 1; j < cs.size(); ++j)
			{
				int a = cs[i], b = cs[j];
				if (a == b)
					continue;
				clusters[size_t(a)].shared[b]++;
				clusters[size_t(b)].shared[a]++;
			}
	}
	for (size_t i = 0; i < clusters.size(); ++i)
		for (const auto& nb : clusters[i].shared)
			clusters[i].adj.push_back(nb.first);
	return true;
}

struct TrialScore
{
	double work;
	float radius;
	int shared;
	int simplify_calls;
};

static TrialScore scoreTrialGroup(const MeshInput& mesh, const clodConfig& config, const std::vector<BuildCluster>& clusters, const std::vector<int>& members, const std::vector<unsigned int>& remap, const float origin[3], float mesh_radius)
{
	using namespace clod;
	TrialScore out = {};
	out.simplify_calls = 1;
	clodMesh build_mesh = makeMesh(mesh);
	std::vector<unsigned int> merged;
	std::vector<clodBounds> bounds;
	std::set<unsigned int> inside;
	for (int m : members)
	{
		const BuildCluster& cl = clusters[size_t(m)];
		merged.insert(merged.end(), cl.indices.begin(), cl.indices.end());
		clodBounds b = {};
		b.center[0] = cl.center[0];
		b.center[1] = cl.center[1];
		b.center[2] = cl.center[2];
		b.radius = cl.radius;
		b.error = 0.f;
		bounds.push_back(b);
		for (unsigned int idx : cl.indices)
			inside.insert(remap[idx]);
	}
	std::vector<unsigned char> locks(build_mesh.vertex_count, 0);
	for (size_t i = 0; i < clusters.size(); ++i)
	{
		bool member = std::find(members.begin(), members.end(), int(i)) != members.end();
		if (member)
			continue;
		for (unsigned int idx : clusters[i].indices)
		{
			unsigned int r = remap[idx];
			if (inside.count(r))
				locks[r] |= 1;
		}
	}
	size_t target = size_t((merged.size() / 3) * config.simplify_ratio) * 3;
	float err = 0.f;
	std::vector<unsigned int> simplified;
	simplify(simplified, config, build_mesh, merged, locks, target, &err);
	clodBounds group = boundsMerge(bounds.data(), bounds.size(), sizeof(clodBounds));
	int input_tris = int(merged.size() / 3);
	int output_tris = int(simplified.size() / 3);
	int terminal = simplified.size() > merged.size() * config.simplify_threshold ? 1 : 0;
	if (terminal)
	{
		group.error = FLT_MAX;
		output_tris = input_tris;
	}
	else
		group.error = std::max(group.error * config.simplify_error_merge_previous, err) + err * config.simplify_error_merge_additive;
	out.radius = group.radius;

	float dirs[12][3];
	buildDirs(dirs);
	const float radii[4] = {1.5f, 2.5f, 5.f, 10.f};
	const float thresholds[3] = {0.001f, 0.002f, 0.004f};
	float proj = 1.f / tanf(45.f * float(M_PI) / 180.f * 0.5f);
	float znear = 0.01f * mesh_radius;
	double sum = 0;
	int n = 0;
	for (int ti = 0; ti < 3; ++ti)
		for (int ri = 0; ri < 4; ++ri)
			for (int v = 0; v < 12; ++v)
			{
				float eye[3] = {
				    origin[0] + dirs[v][0] * radii[ri] * mesh_radius,
				    origin[1] + dirs[v][1] * radii[ri] * mesh_radius,
				    origin[2] + dirs[v][2] * radii[ri] * mesh_radius};
				bool over = buildBoundsError(group, eye[0], eye[1], eye[2], proj, znear) > thresholds[ti];
				sum += terminal ? double(input_tris) : (over ? double(input_tris) : double(output_tris));
				n++;
			}
	out.work = n ? sum / n : 0.0;
	(void)origin;
	return out;
}

} // namespace

bool regroupBuildPartition(const MeshInput& mesh, const clodConfig& config, const LodBake& depth0, int method, PartitionBuildResult* out, std::string* error)
{
	*out = {};
	double t0 = buildNowSec();
	std::vector<BuildCluster> clusters;
	if (!collectBuildClusters(mesh, depth0, clusters, error))
		return false;

	std::vector<int> sizes(size_t(depth0.depth0_group_count), 0);
	for (int g : depth0.depth0_group)
		if (g >= 0 && g < depth0.depth0_group_count)
			sizes[size_t(g)]++;
	std::sort(sizes.begin(), sizes.end(), std::greater<int>());

	std::vector<unsigned int> remap(mesh.positions.size() / 3);
	meshopt_generatePositionRemap(remap.data(), mesh.positions.data(), remap.size(), sizeof(float) * 3);
	float origin[3];
	float mesh_radius = 1.f;
	buildMeshBounds(mesh, origin, mesh_radius);

	std::vector<char> used(clusters.size(), 0);
	out->group_of.assign(clusters.size(), -1);
	out->group_count = int(sizes.size());
	int simplify_calls = 0;
	double score = 0;

	for (int gi = 0; gi < out->group_count; ++gi)
	{
		int want = sizes[size_t(gi)];
		int seed = -1;
		for (size_t i = 0; i < clusters.size(); ++i)
		{
			if (used[i])
				continue;
			if (seed < 0 || clusters[i].tris > clusters[size_t(seed)].tris || (clusters[i].tris == clusters[size_t(seed)].tris && clusters[i].id < clusters[size_t(seed)].id))
				seed = int(i);
		}
		if (seed < 0)
		{
			if (error)
				*error = "no seed cluster left";
			return false;
		}
		std::vector<int> members;
		members.push_back(seed);
		used[size_t(seed)] = 1;
		out->group_of[size_t(seed)] = gi;

		while (int(members.size()) < want)
		{
			int best = -1;
			double best_key = 0;
			unsigned long long best_id = 0;
			bool have = false;
			auto consider = [&](int cand, bool adjacent_only) {
				if (used[size_t(cand)])
					return;
				int shared = 0;
				for (int m : members)
				{
					auto it = clusters[size_t(m)].shared.find(cand);
					if (it != clusters[size_t(m)].shared.end())
						shared += it->second;
				}
				if (adjacent_only && shared == 0)
					return;
				double key = 0;
				if (method == PartitionBuildActivation)
				{
					std::vector<int> trial = members;
					trial.push_back(cand);
					TrialScore ts = scoreTrialGroup(mesh, config, clusters, trial, remap, origin, mesh_radius);
					simplify_calls += ts.simplify_calls;
					key = ts.work;
				}
				else if (method == PartitionBuildSpatial)
				{
					float cx = 0, cy = 0, cz = 0;
					for (int m : members)
					{
						cx += clusters[size_t(m)].center[0];
						cy += clusters[size_t(m)].center[1];
						cz += clusters[size_t(m)].center[2];
					}
					cx /= float(members.size());
					cy /= float(members.size());
					cz /= float(members.size());
					float dx = clusters[size_t(cand)].center[0] - cx;
					float dy = clusters[size_t(cand)].center[1] - cy;
					float dz = clusters[size_t(cand)].center[2] - cz;
					key = double(dx * dx + dy * dy + dz * dz);
				}
				else
					key = -double(shared);
				if (!have || key < best_key - 1e-12 || (fabs(key - best_key) <= 1e-12 && clusters[size_t(cand)].id < best_id))
				{
					have = true;
					best = cand;
					best_key = key;
					best_id = clusters[size_t(cand)].id;
				}
			};
			for (size_t i = 0; i < clusters.size(); ++i)
				consider(int(i), true);
			if (!have)
				for (size_t i = 0; i < clusters.size(); ++i)
					consider(int(i), false);
			if (best < 0)
				break;
			members.push_back(best);
			used[size_t(best)] = 1;
			out->group_of[size_t(best)] = gi;
		}

		TrialScore final_score = scoreTrialGroup(mesh, config, clusters, members, remap, origin, mesh_radius);
		simplify_calls += final_score.simplify_calls;
		score += final_score.work;
	}

	out->score = score;
	out->simplify_calls = simplify_calls;
	out->construct_ms = (buildNowSec() - t0) * 1000.0;
	out->matches_stock = out->group_of == depth0.depth0_group ? 1 : 0;
	for (int g : out->group_of)
		if (g < 0)
		{
			if (error)
				*error = "constructed partition left a cluster unassigned";
			return false;
		}
	return true;
}

std::string regroupBakeHash(const LodBake& bake)
{
	unsigned long long h = 0x6a09e667f3bcc909ull;
	h = mix64(h ^ bake.groups.size());
	for (size_t g = 0; g < bake.groups.size(); ++g)
	{
		const LodGroup& group = bake.groups[g];
		h = mix64(h ^ (unsigned long long)group.depth);
		unsigned int err_bits = 0;
		memcpy(&err_bits, &group.simplified.error, sizeof(err_bits) < sizeof(group.simplified.error) ? sizeof(err_bits) : 4);
		h = mix64(h ^ err_bits);
		h = mix64(h ^ group.clusters.size());
		for (size_t c = 0; c < group.clusters.size(); ++c)
		{
			h = mix64(h ^ (unsigned long long)(group.clusters[c].refined + 2));
			h = mix64(h ^ group.clusters[c].indices.size());
			for (size_t i = 0; i < group.clusters[c].indices.size(); ++i)
				h = mix64(h ^ group.clusters[c].indices[i]);
		}
	}
	char buf[32];
	snprintf(buf, sizeof(buf), "%016llx", h);
	return buf;
}
