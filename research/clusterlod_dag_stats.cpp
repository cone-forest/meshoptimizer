// Export clodviewer-style DAG hierarchy stats for visual-validation arms.
// Research tooling only — not a product preset.

#define CLUSTERLOD_IMPLEMENTATION
#include "meshoptimizer.h"
#include "clusterlod.h"
#include "clusterlod_diffsimp.h"
#include "diffsimp/src/history_internal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

struct EvalCluster
{
	int refined;
	size_t index_count;
	size_t vertex_count;
	std::vector<unsigned int> indices;
	double boundary_inner;
	double boundary_outer;
};

struct EvalGroup
{
	int depth;
	clodBounds simplified;
	std::vector<EvalCluster> clusters;
};

struct EvalBake
{
	std::vector<EvalGroup> groups;
	size_t vertex_count;
};

static int recordBake(void* ctx, clodGroup group, const clodCluster* clusters, size_t cluster_count)
{
	EvalBake* bake = (EvalBake*)ctx;
	EvalGroup rec = {};
	rec.depth = group.depth;
	rec.simplified = group.simplified;
	rec.clusters.resize(cluster_count);
	for (size_t i = 0; i < cluster_count; ++i)
	{
		rec.clusters[i].refined = clusters[i].refined;
		rec.clusters[i].index_count = clusters[i].index_count;
		rec.clusters[i].vertex_count = clusters[i].vertex_count;
		rec.clusters[i].indices.assign(clusters[i].indices, clusters[i].indices + clusters[i].index_count);
		rec.clusters[i].boundary_inner = 0;
		rec.clusters[i].boundary_outer = 0;
	}
	bake->groups.push_back(std::move(rec));
	return int(bake->groups.size()) - 1;
}

static bool loadObj(const char* path, std::vector<float>& positions, std::vector<unsigned int>& indices)
{
	FILE* file = fopen(path, "rb");
	if (!file)
	{
		fprintf(stderr, "failed to open %s\n", path);
		return false;
	}
	char line[8192];
	while (fgets(line, sizeof(line), file))
	{
		if (line[0] == 'v' && line[1] == ' ')
		{
			float x, y, z;
			if (sscanf(line + 2, "%f %f %f", &x, &y, &z) != 3)
			{
				fclose(file);
				return false;
			}
			positions.push_back(x);
			positions.push_back(y);
			positions.push_back(z);
		}
		else if (line[0] == 'f' && (line[1] == ' ' || line[1] == '\t'))
		{
			std::vector<unsigned int> face;
			const char* cursor = line + 2;
			while (*cursor)
			{
				while (*cursor == ' ' || *cursor == '\t')
					cursor++;
				if (*cursor == 0 || *cursor == '\n' || *cursor == '\r')
					break;
				int vertex_index = 0;
				if (sscanf(cursor, "%d", &vertex_index) != 1 || vertex_index <= 0)
				{
					fclose(file);
					return false;
				}
				face.push_back(unsigned(vertex_index - 1));
				while (*cursor && *cursor != ' ' && *cursor != '\t' && *cursor != '\n' && *cursor != '\r')
					cursor++;
			}
			for (size_t k = 1; k + 1 < face.size(); ++k)
			{
				indices.push_back(face[0]);
				indices.push_back(face[k]);
				indices.push_back(face[k + 1]);
			}
		}
	}
	fclose(file);
	return !positions.empty() && !indices.empty();
}

static uint64_t edgeKey(unsigned int a, unsigned int b)
{
	unsigned int lo = a < b ? a : b;
	unsigned int hi = a < b ? b : a;
	return (uint64_t(lo) << 32) | uint64_t(hi);
}

// Border edges of a cluster: undirected edges that appear once in the cluster.
// Shared with another cluster in the same group => boundaryInner; else boundaryOuter.
static void computeGroupBoundaries(EvalGroup& group)
{
	std::unordered_map<uint64_t, int> edge_owner; // -1 = shared/multi, else cluster index
	edge_owner.reserve(65536);

	std::vector<std::vector<uint64_t>> border_edges(group.clusters.size());

	for (size_t ci = 0; ci < group.clusters.size(); ++ci)
	{
		std::unordered_map<uint64_t, int> local;
		const auto& idx = group.clusters[ci].indices;
		for (size_t t = 0; t + 2 < idx.size(); t += 3)
		{
			unsigned int a = idx[t], b = idx[t + 1], c = idx[t + 2];
			uint64_t e0 = edgeKey(a, b), e1 = edgeKey(b, c), e2 = edgeKey(c, a);
			local[e0]++;
			local[e1]++;
			local[e2]++;
		}
		for (const auto& kv : local)
		{
			if (kv.second != 1)
				continue;
			border_edges[ci].push_back(kv.first);
			auto it = edge_owner.find(kv.first);
			if (it == edge_owner.end())
				edge_owner[kv.first] = int(ci);
			else if (it->second != int(ci))
				it->second = -1; // shared between clusters
		}
	}

	for (size_t ci = 0; ci < group.clusters.size(); ++ci)
	{
		double inner = 0, outer = 0;
		for (uint64_t e : border_edges[ci])
		{
			int owner = edge_owner[e];
			if (owner == -1)
				inner += 1.0;
			else
				outer += 1.0;
		}
		group.clusters[ci].boundary_inner = inner;
		group.clusters[ci].boundary_outer = outer;
	}
}

static double boundaryRatio(double inner, double outer)
{
	if (outer > 0.0)
		return inner / outer;
	if (inner > 0.0)
		return INFINITY;
	return 0.0;
}

static clodConfig convergeQ0Config()
{
	clodConfig c = clodDefaultConfig(128);
	c.cluster_spatial = true;
	c.cluster_fill_weight = 0.3f;
	c.cluster_split_factor = 2.f;
	c.simplify_ratio = 0.5f;
	c.simplify_error_merge_previous = 2.25f;
	c.simplify_error_merge_additive = 0.25f;
	c.partition_size = 16;
	c.partition_repair_passes = 0;
	return c;
}

static EvalBake runBake(const std::vector<float>& positions, const std::vector<unsigned int>& indices, clodConfig config, bool use_diffsimp)
{
	clodMesh mesh = {};
	mesh.indices = indices.data();
	mesh.index_count = indices.size();
	mesh.vertex_count = positions.size() / 3;
	mesh.vertex_positions = positions.data();
	mesh.vertex_positions_stride = sizeof(float) * 3;

	clodDiffsimpContext diff_ctx = {};
	std::vector<diffsimp_History*> histories;
	if (use_diffsimp)
	{
		diff_ctx.snap_to_survivor = 0;
		diff_ctx.group_histories = &histories;
		clodUseDiffsimp(&config, &diff_ctx);
	}

	EvalBake bake = {};
	bake.vertex_count = mesh.vertex_count;
	clodBuild(config, mesh, &bake, recordBake);

	for (size_t i = 0; i < histories.size(); ++i)
		diffsimp_historyDestroy(histories[i]);
	return bake;
}

static void writeJsonNumber(FILE* f, double v)
{
	if (!isfinite(v))
		fprintf(f, "null"); // Infinity encoded as null; HTML treats as ∞ bin
	else
		fprintf(f, "%.6g", v);
}

static void writeHistogram(FILE* f, const std::vector<double>& ratios, int num_bins)
{
	std::vector<double> finite;
	finite.reserve(ratios.size());
	int inf_count = 0;
	for (double r : ratios)
	{
		if (isfinite(r))
			finite.push_back(r);
		else
			inf_count++;
	}
	double minv = 0, maxv = 1;
	if (!finite.empty())
	{
		minv = *std::min_element(finite.begin(), finite.end());
		maxv = *std::max_element(finite.begin(), finite.end());
	}
	double span = maxv - minv;
	if (span <= 0)
		span = 1;
	std::vector<int> counts(num_bins, 0);
	for (double r : finite)
	{
		int bin = int((r - minv) / span * num_bins);
		if (bin >= num_bins)
			bin = num_bins - 1;
		if (bin < 0)
			bin = 0;
		counts[bin]++;
	}
	counts[num_bins - 1] += inf_count;

	fprintf(f, "{\n");
	fprintf(f, "        \"min\": %.6g,\n", minv);
	fprintf(f, "        \"max\": %.6g,\n", maxv);
	fprintf(f, "        \"count\": %zu,\n", ratios.size());
	fprintf(f, "        \"infinite\": %d,\n", inf_count);
	double sum = 0;
	int nfin = int(finite.size());
	for (double r : finite)
		sum += r;
	fprintf(f, "        \"mean\": ");
	writeJsonNumber(f, nfin ? sum / nfin : 0);
	fprintf(f, ",\n");
	fprintf(f, "        \"bins\": [");
	for (int i = 0; i < num_bins; ++i)
	{
		double x0 = minv + span * i / num_bins;
		double x1 = minv + span * (i + 1) / num_bins;
		fprintf(f, "%s{\"x0\":%.6g,\"x1\":%.6g,\"count\":%d}", i ? "," : "", x0, x1, counts[i]);
	}
	fprintf(f, "]\n");
	fprintf(f, "      }");
}

static bool writeStatsJson(const char* path, const char* mesh, const char* arm, const EvalBake& bake, double bake_ms)
{
	FILE* f = fopen(path, "wb");
	if (!f)
		return false;

	// Flatten clusters with groupId for clodviewer-compatible stats.
	struct FlatCluster
	{
		int group_id;
		int depth;
		size_t tris;
		size_t verts;
		double ratio;
	};
	std::vector<FlatCluster> flats;
	std::vector<double> cluster_ratios;
	std::vector<double> group_ratios;

	for (size_t gi = 0; gi < bake.groups.size(); ++gi)
	{
		const EvalGroup& g = bake.groups[gi];
		double g_inner = 0, g_outer = 0;
		for (const auto& c : g.clusters)
		{
			FlatCluster fc;
			fc.group_id = int(gi);
			fc.depth = g.depth;
			fc.tris = c.index_count / 3;
			fc.verts = c.vertex_count;
			fc.ratio = boundaryRatio(c.boundary_inner, c.boundary_outer);
			flats.push_back(fc);
			cluster_ratios.push_back(fc.ratio);
			g_inner += c.boundary_inner;
			g_outer += c.boundary_outer;
		}
		group_ratios.push_back(boundaryRatio(g_inner, g_outer));
	}

	std::map<int, std::vector<size_t>> depth_to_flat;
	for (size_t i = 0; i < flats.size(); ++i)
		depth_to_flat[flats[i].depth].push_back(i);

	std::vector<int> depths;
	for (const auto& kv : depth_to_flat)
		depths.push_back(kv.first);

	size_t total_clusters = flats.size();
	size_t total_tris = 0;
	for (const auto& c : flats)
		total_tris += c.tris;
	int max_depth = depths.empty() ? 0 : depths.back();

	size_t initial_clusters = depth_to_flat.empty() ? 1 : depth_to_flat.begin()->second.size();
	size_t initial_tris = 0;
	if (!depth_to_flat.empty())
		for (size_t i : depth_to_flat.begin()->second)
			initial_tris += flats[i].tris;
	if (initial_clusters == 0)
		initial_clusters = 1;
	if (initial_tris == 0)
		initial_tris = 1;

	fprintf(f, "{\n");
	fprintf(f, "  \"schema\": \"clodviewer_hierarchy_stats/v1\",\n");
	fprintf(f, "  \"mesh\": \"%s\",\n", mesh);
	fprintf(f, "  \"arm\": \"%s\",\n", arm);
	fprintf(f, "  \"bake_ms\": %.3f,\n", bake_ms);
	fprintf(f, "  \"totalClusters\": %zu,\n", total_clusters);
	fprintf(f, "  \"totalTriangles\": %zu,\n", total_tris);
	fprintf(f, "  \"maxDepth\": %d,\n", max_depth);
	fprintf(f, "  \"groupCount\": %zu,\n", bake.groups.size());

	fprintf(f, "  \"levels\": [\n");
	for (size_t li = 0; li < depths.size(); ++li)
	{
		int depth = depths[li];
		const auto& idxs = depth_to_flat[depth];
		std::map<int, int> tri_occ;
		std::map<int, int> vtx_occ;
		size_t cluster_count = idxs.size();
		size_t triangle_count = 0;
		for (size_t i : idxs)
		{
			triangle_count += flats[i].tris;
			tri_occ[int(flats[i].tris)]++;
			vtx_occ[int(flats[i].verts)]++;
		}
		fprintf(f, "    {\n");
		fprintf(f, "      \"depth\": %d,\n", depth);
		fprintf(f, "      \"clusterCount\": %zu,\n", cluster_count);
		fprintf(f, "      \"triangleCount\": %zu,\n", triangle_count);
		fprintf(f, "      \"occupancyDistribution\": {");
		bool first = true;
		for (const auto& kv : tri_occ)
		{
			fprintf(f, "%s\"%d\":%d", first ? "" : ",", kv.first, kv.second);
			first = false;
		}
		fprintf(f, "},\n");
		fprintf(f, "      \"vertexOccupancyDistribution\": {");
		first = true;
		for (const auto& kv : vtx_occ)
		{
			fprintf(f, "%s\"%d\":%d", first ? "" : ",", kv.first, kv.second);
			first = false;
		}
		fprintf(f, "}\n");
		fprintf(f, "    }%s\n", li + 1 < depths.size() ? "," : "");
	}
	fprintf(f, "  ],\n");

	fprintf(f, "  \"lodProgression\": [\n");
	for (size_t li = 0; li < depths.size(); ++li)
	{
		int depth = depths[li];
		const auto& idxs = depth_to_flat[depth];
		size_t cluster_count = idxs.size();
		size_t triangle_count = 0;
		for (size_t i : idxs)
			triangle_count += flats[i].tris;
		double ratio = double(cluster_count) / double(initial_clusters);
		double tri_ratio = double(triangle_count) / double(initial_tris);
		fprintf(f, "    {\"depth\":%d,\"clusterCount\":%zu,\"triangleCount\":%zu,\"ratioToInitial\":%.6g,\"triangleRatioToInitial\":%.6g}%s\n",
		    depth, cluster_count, triangle_count, ratio, tri_ratio, li + 1 < depths.size() ? "," : "");
	}
	fprintf(f, "  ],\n");

	fprintf(f, "  \"boundaryRatios\": {\n");
	fprintf(f, "    \"clusters\": ");
	writeHistogram(f, cluster_ratios, 14);
	fprintf(f, ",\n");
	fprintf(f, "    \"groups\": ");
	writeHistogram(f, group_ratios, 14);
	fprintf(f, "\n");
	fprintf(f, "  }\n");
	fprintf(f, "}\n");
	fclose(f);
	return true;
}

static void usage()
{
	fprintf(stderr,
	    "usage: clusterlod_dag_stats --obj PATH --arm stock|diffsimp|converge --out-json PATH\n"
	    "       [--max-diffsimp-tris N]\n");
}

int main(int argc, char** argv)
{
	const char* obj_path = NULL;
	const char* arm = NULL;
	const char* out_json = NULL;
	size_t max_diffsimp_tris = 150000;

	for (int i = 1; i < argc; ++i)
	{
		if (!strcmp(argv[i], "--obj") && i + 1 < argc)
			obj_path = argv[++i];
		else if (!strcmp(argv[i], "--arm") && i + 1 < argc)
			arm = argv[++i];
		else if (!strcmp(argv[i], "--out-json") && i + 1 < argc)
			out_json = argv[++i];
		else if (!strcmp(argv[i], "--max-diffsimp-tris") && i + 1 < argc)
			max_diffsimp_tris = (size_t)strtoull(argv[++i], NULL, 10);
		else if (!strcmp(argv[i], "--help"))
		{
			usage();
			return 0;
		}
		else
		{
			usage();
			return 1;
		}
	}
	if (!obj_path || !arm || !out_json)
	{
		usage();
		return 1;
	}

	std::vector<float> positions;
	std::vector<unsigned int> indices;
	if (!loadObj(obj_path, positions, indices))
		return 1;

	const char* slash = strrchr(obj_path, '/');
	std::string mesh = slash ? slash + 1 : obj_path;
	if (mesh.size() > 4 && mesh.substr(mesh.size() - 4) == ".obj")
		mesh = mesh.substr(0, mesh.size() - 4);

	size_t tris = indices.size() / 3;
	bool use_diffsimp = false;
	clodConfig config = clodDefaultConfig(128);
	if (!strcmp(arm, "stock"))
		config = clodDefaultConfig(128);
	else if (!strcmp(arm, "diffsimp"))
	{
		if (tris > max_diffsimp_tris)
		{
			fprintf(stderr, "skip DiffSimp for %s (%zu tris > %zu)\n", mesh.c_str(), tris, max_diffsimp_tris);
			return 2;
		}
		use_diffsimp = true;
	}
	else if (!strcmp(arm, "converge"))
		config = convergeQ0Config();
	else
	{
		fprintf(stderr, "unknown arm %s\n", arm);
		return 1;
	}

	printf("mesh=%s tris=%zu arm=%s\n", mesh.c_str(), tris, arm);
	auto t0 = std::chrono::steady_clock::now();
	EvalBake bake = runBake(positions, indices, config, use_diffsimp);
	auto t1 = std::chrono::steady_clock::now();
	double bake_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

	for (auto& g : bake.groups)
		computeGroupBoundaries(g);

	if (!writeStatsJson(out_json, mesh.c_str(), arm, bake, bake_ms))
	{
		fprintf(stderr, "failed to write %s\n", out_json);
		return 1;
	}
	printf("wrote %s groups=%zu clusters_total bake_ms=%.1f\n", out_json, bake.groups.size(), bake_ms);
	return 0;
}
