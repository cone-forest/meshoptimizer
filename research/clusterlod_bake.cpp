#define CLUSTERLOD_IMPLEMENTATION
#include "meshoptimizer.h"
#include "clusterlod.h"
#include "clusterlod_diffsimp.h"

#include <errno.h>
#include <float.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>

#include <string>
#include <vector>

struct BCluster
{
	int refined;
	std::vector<unsigned int> indices;
	int snapshot; // -1 when the cluster has no position buffer
};

struct BGroup
{
	int depth;
	float error;
	float radius;
	float center[3];
	std::vector<BCluster> clusters;
	int snapshot;
};

struct BakeOut
{
	std::vector<BGroup> groups;
	std::vector<std::vector<float>> snapshots;
	size_t vertex_count;
};

static int recordBake(void* ctx, clodGroup group, const clodCluster* clusters, size_t cluster_count)
{
	BakeOut* bake = (BakeOut*)ctx;
	int id = int(bake->groups.size());

	BGroup rec = {};
	rec.depth = group.depth;
	rec.error = group.simplified.error;
	rec.radius = group.simplified.radius;
	rec.center[0] = group.simplified.center[0];
	rec.center[1] = group.simplified.center[1];
	rec.center[2] = group.simplified.center[2];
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
		bake->snapshots.push_back(snap);
	}

	rec.clusters.resize(cluster_count);
	for (size_t i = 0; i < cluster_count; ++i)
	{
		rec.clusters[i].refined = clusters[i].refined;
		rec.clusters[i].snapshot = rec.snapshot;
		rec.clusters[i].indices.assign(clusters[i].indices, clusters[i].indices + clusters[i].index_count);
	}

	bake->groups.push_back(rec);
	return id;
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
				fprintf(stderr, "bad vertex in %s\n", path);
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
					fprintf(stderr, "bad face in %s\n", path);
					fclose(file);
					return false;
				}
				unsigned int zero_based = unsigned(vertex_index - 1);
				if (zero_based >= positions.size() / 3)
				{
					fprintf(stderr, "face index out of range in %s\n", path);
					fclose(file);
					return false;
				}
				face.push_back(zero_based);
				while (*cursor && *cursor != ' ' && *cursor != '\t' && *cursor != '\n' && *cursor != '\r')
					cursor++;
			}
			if (face.size() < 3)
			{
				fprintf(stderr, "face with fewer than 3 vertices in %s\n", path);
				fclose(file);
				return false;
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
	if (positions.empty() || indices.empty())
	{
		fprintf(stderr, "empty mesh %s\n", path);
		return false;
	}
	return true;
}

static bool ensureDir(const char* path)
{
	if (mkdir(path, 0755) == 0 || errno == EEXIST)
		return true;
	fprintf(stderr, "mkdir %s failed\n", path);
	return false;
}

static bool writeDump(const char* path, const BakeOut& bake)
{
	FILE* file = fopen(path, "w");
	if (!file)
		return false;

	fprintf(file, "groups %zu\n", bake.groups.size());
	for (size_t g = 0; g < bake.groups.size(); ++g)
	{
		const BGroup& group = bake.groups[g];
		fprintf(file, "group %zu depth %d error %.9g radius %.9g center %.9g %.9g %.9g clusters %zu\n",
		    g, group.depth, group.error, group.radius, group.center[0], group.center[1], group.center[2], group.clusters.size());
		for (size_t c = 0; c < group.clusters.size(); ++c)
		{
			const BCluster& cluster = group.clusters[c];
			fprintf(file, "cluster refined %d index_count %zu positions %d\n",
			    cluster.refined, cluster.indices.size(), cluster.snapshot >= 0 ? 1 : 0);
			fprintf(file, "indices");
			for (size_t i = 0; i < cluster.indices.size(); ++i)
				fprintf(file, " %u", cluster.indices[i]);
			fprintf(file, "\n");
			if (cluster.snapshot >= 0)
			{
				const std::vector<float>& snap = bake.snapshots[size_t(cluster.snapshot)];
				std::vector<unsigned char> seen(bake.vertex_count, 0);
				for (size_t i = 0; i < cluster.indices.size(); ++i)
				{
					unsigned int v = cluster.indices[i];
					if (v >= bake.vertex_count || seen[v])
						continue;
					seen[v] = 1;
					fprintf(file, "p %u %.9g %.9g %.9g\n", v, snap[v * 3 + 0], snap[v * 3 + 1], snap[v * 3 + 2]);
				}
			}
		}
	}

	fclose(file);
	return true;
}

static bool writeObjCut(const char* path, const BakeOut& bake, const std::vector<float>& original, int cut_depth)
{
	FILE* file = fopen(path, "w");
	if (!file)
		return false;

	fprintf(file, "# clusterlod cut depth %d\n", cut_depth);
	unsigned int next_vertex = 1;
	for (size_t g = 0; g < bake.groups.size(); ++g)
	{
		const BGroup& group = bake.groups[g];
		bool keep = group.depth == cut_depth || (cut_depth > 0 && group.depth < cut_depth && group.error == FLT_MAX);
		if (cut_depth == 0)
			keep = group.depth == 0;
		if (!keep)
			continue;

		const std::vector<float>* snap = NULL;
		if (group.snapshot >= 0)
			snap = &bake.snapshots[size_t(group.snapshot)];

		for (size_t c = 0; c < group.clusters.size(); ++c)
		{
			const BCluster& cluster = group.clusters[c];
			for (size_t i = 0; i + 2 < cluster.indices.size(); i += 3)
			{
				unsigned int tri[3] = {cluster.indices[i], cluster.indices[i + 1], cluster.indices[i + 2]};
				for (int k = 0; k < 3; ++k)
				{
					unsigned int v = tri[k];
					const float* p = snap ? &(*snap)[v * 3] : &original[v * 3];
					fprintf(file, "v %.9g %.9g %.9g\n", p[0], p[1], p[2]);
				}
				fprintf(file, "f %u %u %u\n", next_vertex, next_vertex + 1, next_vertex + 2);
				next_vertex += 3;
			}
		}
	}

	fclose(file);
	return next_vertex > 1;
}

static bool dagOk(const BakeOut& bake)
{
	bool any_terminal = false;
	bool any_nonterminal = false;
	for (size_t g = 0; g < bake.groups.size(); ++g)
	{
		float err = bake.groups[g].error;
		if (err == FLT_MAX)
			any_terminal = true;
		else if (!(err >= 0.f && err < FLT_MAX))
		{
			fprintf(stderr, "group %zu error is not finite (%g)\n", g, err);
			return false;
		}
		else
			any_nonterminal = true;

		for (size_t c = 0; c < bake.groups[g].clusters.size(); ++c)
		{
			int refined = bake.groups[g].clusters[c].refined;
			if (refined == -1)
				continue;
			if (refined < 0 || refined >= int(g))
			{
				fprintf(stderr, "group %zu cluster %zu refined %d is not an earlier group\n", g, c, refined);
				return false;
			}
			if (err != FLT_MAX && err < bake.groups[size_t(refined)].error)
			{
				fprintf(stderr, "group %zu error %g < child %d error %g\n", g, err, refined, bake.groups[size_t(refined)].error);
				return false;
			}
		}
	}
	if (!any_terminal || !any_nonterminal)
	{
		fprintf(stderr, "dag missing terminal or non-terminal groups (groups=%zu)\n", bake.groups.size());
		return false;
	}
	return true;
}

static bool seamsUnmoved(const BakeOut& bake, const std::vector<float>& original)
{
	int max_depth = 0;
	for (size_t g = 0; g < bake.groups.size(); ++g)
		if (bake.groups[g].depth > max_depth)
			max_depth = bake.groups[g].depth;

	// Groups publish their pre-hook snapshots, so the last group of depth-1
	// does not yet include its own interior vertex moves; the first group of
	// depth starts from the true post-(depth-1) positions.
	std::vector<const std::vector<float>*> level_start(size_t(max_depth) + 1, NULL);
	for (size_t g = 0; g < bake.groups.size(); ++g)
	{
		int d = bake.groups[g].depth;
		if (bake.groups[g].snapshot >= 0 && !level_start[size_t(d)])
			level_start[size_t(d)] = &bake.snapshots[size_t(bake.groups[g].snapshot)];
	}

	for (int depth = 0; depth <= max_depth; ++depth)
	{
		const std::vector<float>* incoming = (depth == 0) ? &original : level_start[size_t(depth)];
		if (!incoming)
		{
			fprintf(stderr, "missing positions for depth %d\n", depth);
			return false;
		}

		std::vector<int> group_hits(bake.vertex_count, 0);
		for (size_t g = 0; g < bake.groups.size(); ++g)
		{
			if (bake.groups[g].depth != depth || bake.groups[g].snapshot < 0)
				continue;
			std::vector<unsigned char> seen(bake.vertex_count, 0);
			for (size_t c = 0; c < bake.groups[g].clusters.size(); ++c)
			{
				const BCluster& cluster = bake.groups[g].clusters[c];
				for (size_t i = 0; i < cluster.indices.size(); ++i)
				{
					unsigned int v = cluster.indices[i];
					if (v >= bake.vertex_count || seen[v])
						continue;
					seen[v] = 1;
					group_hits[v]++;
				}
			}
		}

		for (size_t g = 0; g < bake.groups.size(); ++g)
		{
			if (bake.groups[g].depth != depth || bake.groups[g].snapshot < 0)
				continue;
			const std::vector<float>& snap = bake.snapshots[size_t(bake.groups[g].snapshot)];
			std::vector<unsigned char> seen(bake.vertex_count, 0);
			for (size_t c = 0; c < bake.groups[g].clusters.size(); ++c)
			{
				const BCluster& cluster = bake.groups[g].clusters[c];
				for (size_t i = 0; i < cluster.indices.size(); ++i)
				{
					unsigned int v = cluster.indices[i];
					if (v >= bake.vertex_count || seen[v] || group_hits[v] < 2)
						continue;
					seen[v] = 1;
					if (snap[v * 3 + 0] != (*incoming)[v * 3 + 0] ||
					    snap[v * 3 + 1] != (*incoming)[v * 3 + 1] ||
					    snap[v * 3 + 2] != (*incoming)[v * 3 + 2])
					{
						fprintf(stderr, "locked seam vertex %u moved at depth %d\n", v, depth);
						return false;
					}
				}
			}
		}
	}
	return true;
}

static bool snapMatches(const BakeOut& bake, const std::vector<float>& original)
{
	for (size_t g = 0; g < bake.groups.size(); ++g)
	{
		if (bake.groups[g].snapshot < 0)
		{
			fprintf(stderr, "snap group %zu has no positions\n", g);
			return false;
		}
		const std::vector<float>& snap = bake.snapshots[size_t(bake.groups[g].snapshot)];
		for (size_t c = 0; c < bake.groups[g].clusters.size(); ++c)
		{
			const BCluster& cluster = bake.groups[g].clusters[c];
			for (size_t i = 0; i < cluster.indices.size(); ++i)
			{
				unsigned int v = cluster.indices[i];
				if (snap[v * 3 + 0] != original[v * 3 + 0] ||
				    snap[v * 3 + 1] != original[v * 3 + 1] ||
				    snap[v * 3 + 2] != original[v * 3 + 2])
				{
					fprintf(stderr, "snap vertex %u moved in group %zu\n", v, g);
					return false;
				}
			}
		}
	}
	return true;
}

static bool stockHasNoPositions(const BakeOut& bake)
{
	for (size_t g = 0; g < bake.groups.size(); ++g)
	{
		if (bake.groups[g].snapshot >= 0)
		{
			fprintf(stderr, "stock group %zu published positions\n", g);
			return false;
		}
	}
	return true;
}

static void usage()
{
	fprintf(stderr, "usage: clusterlod_bake [--diffsimp|--stock|--snap] [--obj path] [--out dir]\n");
	fprintf(stderr, "default obj: demo/pirate.obj\n");
}

int main(int argc, char** argv)
{
	const char* obj_path = "demo/pirate.obj";
	const char* out_dir = "clod-bake";
	int mode = -1;

	for (int i = 1; i < argc; ++i)
	{
		if (strcmp(argv[i], "--stock") == 0)
			mode = 0;
		else if (strcmp(argv[i], "--diffsimp") == 0)
			mode = 1;
		else if (strcmp(argv[i], "--snap") == 0)
			mode = 2;
		else if (strcmp(argv[i], "--obj") == 0 && i + 1 < argc)
			obj_path = argv[++i];
		else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc)
			out_dir = argv[++i];
		else if (strcmp(argv[i], "--help") == 0)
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

	if (mode < 0)
	{
		usage();
		return 1;
	}

	std::vector<float> positions;
	std::vector<unsigned int> indices;
	if (!loadObj(obj_path, positions, indices))
		return 1;

	const char* mode_name = mode == 0 ? "stock" : (mode == 2 ? "snap" : "diffsimp");
	printf("loaded %s vertices=%zu triangles=%zu mode=%s\n", obj_path, positions.size() / 3, indices.size() / 3, mode_name);

	clodMesh mesh = {};
	mesh.indices = indices.data();
	mesh.index_count = indices.size();
	mesh.vertex_count = positions.size() / 3;
	mesh.vertex_positions = positions.data();
	mesh.vertex_positions_stride = sizeof(float) * 3;

	clodConfig config = clodDefaultConfig(128);
	clodDiffsimpContext diff_ctx = {};
	std::vector<diffsimp_History*> histories;
	if (mode == 1)
	{
		diff_ctx.snap_to_survivor = 0;
		diff_ctx.group_histories = &histories;
		clodUseDiffsimp(&config, &diff_ctx);
	}
	else if (mode == 2)
	{
		diff_ctx.snap_to_survivor = 1;
		diff_ctx.group_histories = &histories;
		clodUseDiffsimp(&config, &diff_ctx);
	}

	BakeOut bake = {};
	bake.vertex_count = mesh.vertex_count;
	clodBuild(config, mesh, &bake, recordBake);
	for (size_t h = 0; h < histories.size(); ++h)
		diffsimp_historyDestroy(histories[h]);

	if (!dagOk(bake))
		return 1;
	if (mode == 0 && !stockHasNoPositions(bake))
		return 1;
	if (mode != 0 && !seamsUnmoved(bake, positions))
		return 1;
	if (mode == 2 && !snapMatches(bake, positions))
		return 1;

	if (!ensureDir(out_dir))
		return 1;
	std::string dir = std::string(out_dir) + "/" + mode_name;
	if (!ensureDir(dir.c_str()))
		return 1;

	std::string dump_path = dir + "/dump.txt";
	std::string finest_path = dir + "/finest.obj";
	std::string mid_path = dir + "/mid.obj";
	if (!writeDump(dump_path.c_str(), bake))
	{
		fprintf(stderr, "failed to write %s\n", dump_path.c_str());
		return 1;
	}

	int max_depth = 0;
	for (size_t g = 0; g < bake.groups.size(); ++g)
		if (bake.groups[g].depth > max_depth)
			max_depth = bake.groups[g].depth;
	int mid_depth = max_depth / 2;

	if (!writeObjCut(finest_path.c_str(), bake, positions, 0) || !writeObjCut(mid_path.c_str(), bake, positions, mid_depth))
	{
		fprintf(stderr, "failed to write obj cuts\n");
		return 1;
	}

	printf("wrote %s groups=%zu max_depth=%d mid=%d\n", dir.c_str(), bake.groups.size(), max_depth, mid_depth);
	return 0;
}
