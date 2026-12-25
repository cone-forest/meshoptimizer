// GPU timing of cluster LOD cuts baked by this fork.
// The renderer imports exact groups, snapshots, bounds and the fork error test.
// It does not rebuild a hierarchy.
#define _USE_MATH_DEFINES
#include "meshoptimizer.h"
#include "clusterlod.h"
#include "clusterlod_regroup.h"

#include <cuda_runtime.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <map>
#include <random>
#include <string>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

struct GpuCluster
{
	int vert_offset;
	int vert_count;
	int index_offset;
	int index_count;
};

struct GpuSelected
{
	int cluster;
	int scratch_offset;
};

struct GpuCamera
{
	float view[16];
	float cot_half;
	float znear;
	int width;
	int height;
};

extern "C" int clodGpuClear(unsigned int* depth, int n, cudaStream_t stream);
extern "C" int clodGpuTransform(const float* positions, const GpuCluster* clusters, const GpuSelected* selected, int nsel, GpuCamera cam, float* screen, cudaStream_t stream);
extern "C" int clodGpuRaster(const float* screen, const unsigned int* indices, const GpuCluster* clusters, const GpuSelected* selected, const int* tri_cluster, const int* tri_local, int ntri, GpuCamera cam, unsigned int* depth, cudaStream_t stream);

static const int kViews = 12;
static const float kFovyDeg = 45.f;
static const int kThresholds[] = {1, 2, 4};
static const float kRadii[] = {1.5f, 2.5f, 5.f, 10.f};
static const int kRadiusCount = 4;
static const int kWidth = 1920;
static const int kHeight = 1080;
static const int kBlocks = 20;
static const int kWarmup = 3;

struct Vec3
{
	float x, y, z;
};

static Vec3 v3(float x, float y, float z) { return {x, y, z}; }
static Vec3 add(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static Vec3 sub(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static Vec3 scale(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
static float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static Vec3 cross(Vec3 a, Vec3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
static float len(Vec3 a) { return sqrtf(dot(a, a)); }
static Vec3 norm(Vec3 a)
{
	float l = len(a);
	return l > 0.f ? scale(a, 1.f / l) : a;
}

static float pixelThreshold(int pixels) { return float(pixels) * 1e-3f; }

static void meshBounds(const std::vector<float>& positions, Vec3& center, float& radius)
{
	float minx = positions[0], maxx = positions[0], miny = positions[1], maxy = positions[1], minz = positions[2], maxz = positions[2];
	for (size_t i = 0; i + 2 < positions.size(); i += 3)
	{
		minx = fminf(minx, positions[i]);
		maxx = fmaxf(maxx, positions[i]);
		miny = fminf(miny, positions[i + 1]);
		maxy = fmaxf(maxy, positions[i + 1]);
		minz = fminf(minz, positions[i + 2]);
		maxz = fmaxf(maxz, positions[i + 2]);
	}
	center = {(minx + maxx) * 0.5f, (miny + maxy) * 0.5f, (minz + maxz) * 0.5f};
	float dx = maxx - minx, dy = maxy - miny, dz = maxz - minz;
	radius = 0.5f * sqrtf(dx * dx + dy * dy + dz * dz);
	if (radius <= 1e-8f)
		radius = 1.f;
}

static void lookAt(Vec3 eye, Vec3 center, Vec3 up, float m[16])
{
	Vec3 f = norm(sub(center, eye));
	Vec3 s = norm(cross(f, up));
	Vec3 u = cross(s, f);
	m[0] = s.x;
	m[1] = u.x;
	m[2] = -f.x;
	m[3] = 0;
	m[4] = s.y;
	m[5] = u.y;
	m[6] = -f.y;
	m[7] = 0;
	m[8] = s.z;
	m[9] = u.z;
	m[10] = -f.z;
	m[11] = 0;
	m[12] = -dot(s, eye);
	m[13] = -dot(u, eye);
	m[14] = dot(f, eye);
	m[15] = 1;
}

static void buildIcosahedronDirs(std::vector<Vec3>& dirs)
{
	float t = (1.f + sqrtf(5.f)) * 0.5f;
	float raw[12][3] = {{0, 1, t}, {0, 1, -t}, {0, -1, t}, {0, -1, -t}, {1, t, 0}, {1, -t, 0}, {-1, t, 0}, {-1, -t, 0}, {t, 0, 1}, {t, 0, -1}, {-t, 0, 1}, {-t, 0, -1}};
	dirs.resize(12);
	for (int i = 0; i < 12; ++i)
		dirs[i] = norm(v3(raw[i][0], raw[i][1], raw[i][2]));
}

static bool loadObj(const char* path, MeshInput& mesh)
{
	FILE* file = fopen(path, "rb");
	if (!file)
		return false;
	char line[8192];
	mesh.positions.clear();
	mesh.indices.clear();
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
			mesh.positions.push_back(x);
			mesh.positions.push_back(y);
			mesh.positions.push_back(z);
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
				mesh.indices.push_back(face[0]);
				mesh.indices.push_back(face[k]);
				mesh.indices.push_back(face[k + 1]);
			}
		}
	}
	fclose(file);
	return !mesh.positions.empty() && !mesh.indices.empty();
}

static float boundsErrorF(const clodBounds& bounds, float cx, float cy, float cz, float proj, float znear)
{
	float dx = bounds.center[0] - cx, dy = bounds.center[1] - cy, dz = bounds.center[2] - cz;
	float d = sqrtf(dx * dx + dy * dy + dz * dz) - bounds.radius;
	return bounds.error / (d > znear ? d : znear) * (proj * 0.5f);
}

static clodConfig incumbentConfig()
{
	clodConfig c = clodDefaultConfig(128);
	c.cluster_spatial = true;
	c.cluster_fill_weight = 0.3f;
	c.cluster_split_factor = 2.f;
	c.simplify_ratio = 0.5f;
	c.simplify_error_merge_previous = 2.25f;
	c.simplify_error_merge_additive = 0.25f;
	c.partition_size = 16;
	return c;
}

static void mkdirp(const std::string& path)
{
	std::string cur;
	for (size_t i = 0; i < path.size(); ++i)
	{
		cur.push_back(path[i]);
		if (path[i] == '/' || i + 1 == path.size())
			mkdir(cur.c_str(), 0755);
	}
}

struct PackedBake
{
	std::string name;
	std::string hash;
	LodBake bake;
	std::vector<float> positions;
	std::vector<unsigned int> indices;
	std::vector<GpuCluster> clusters;
	int reverse_layout;
};

static void packBake(const LodBake& bake, const MeshInput& mesh, int reverse_layout, PackedBake& out)
{
	out.bake = bake;
	out.hash = regroupBakeHash(bake);
	out.reverse_layout = reverse_layout;
	out.positions.clear();
	out.indices.clear();
	out.clusters.clear();

	struct Item
	{
		int group;
		int cluster;
	};
	std::vector<Item> order;
	for (size_t g = 0; g < bake.groups.size(); ++g)
		for (size_t c = 0; c < bake.groups[g].clusters.size(); ++c)
			order.push_back({int(g), int(c)});
	if (reverse_layout)
		std::reverse(order.begin(), order.end());

	// Cluster table stays indexed by the bake's canonical cluster id.
	int canonical = 0;
	for (size_t g = 0; g < bake.groups.size(); ++g)
		canonical += int(bake.groups[g].clusters.size());
	out.clusters.assign(size_t(canonical), GpuCluster{});

	for (const Item& item : order)
	{
		const LodGroup& group = bake.groups[size_t(item.group)];
		const LodCluster& cluster = group.clusters[size_t(item.cluster)];
		const std::vector<float>& src = group.snapshot >= 0 ? bake.snapshots[size_t(group.snapshot)] : mesh.positions;
		std::map<unsigned int, unsigned int> local;
		GpuCluster packed = {};
		packed.vert_offset = int(out.positions.size() / 3);
		packed.index_offset = int(out.indices.size());
		packed.index_count = int(cluster.indices.size());
		for (unsigned int idx : cluster.indices)
		{
			auto it = local.find(idx);
			if (it == local.end())
			{
				unsigned int lid = unsigned(local.size());
				local[idx] = lid;
				out.positions.push_back(src[idx * 3 + 0]);
				out.positions.push_back(src[idx * 3 + 1]);
				out.positions.push_back(src[idx * 3 + 2]);
			}
			out.indices.push_back(local[idx]);
		}
		packed.vert_count = int(local.size());
		int cid = 0;
		for (int g = 0; g < item.group; ++g)
			cid += int(bake.groups[size_t(g)].clusters.size());
		cid += item.cluster;
		out.clusters[size_t(cid)] = packed;
	}
}

struct DeviceBake
{
	float* positions;
	unsigned int* indices;
	GpuCluster* clusters;
	int cluster_count;
	int vert_count;
	int index_count;
};

static void uploadBake(const PackedBake& packed, DeviceBake& dev)
{
	dev = {};
	dev.cluster_count = int(packed.clusters.size());
	dev.vert_count = int(packed.positions.size() / 3);
	dev.index_count = int(packed.indices.size());
	cudaMalloc(&dev.positions, packed.positions.size() * sizeof(float));
	cudaMalloc(&dev.indices, packed.indices.size() * sizeof(unsigned int));
	cudaMalloc(&dev.clusters, packed.clusters.size() * sizeof(GpuCluster));
	cudaMemcpy(dev.positions, packed.positions.data(), packed.positions.size() * sizeof(float), cudaMemcpyHostToDevice);
	cudaMemcpy(dev.indices, packed.indices.data(), packed.indices.size() * sizeof(unsigned int), cudaMemcpyHostToDevice);
	cudaMemcpy(dev.clusters, packed.clusters.data(), packed.clusters.size() * sizeof(GpuCluster), cudaMemcpyHostToDevice);
}

static void freeBake(DeviceBake& dev)
{
	cudaFree(dev.positions);
	cudaFree(dev.indices);
	cudaFree(dev.clusters);
	dev = {};
}

struct Selection
{
	std::vector<int> cluster_ids;
	std::vector<GpuSelected> selected;
	std::vector<int> tri_cluster;
	std::vector<int> tri_local;
	size_t triangles;
	size_t vertices;
	std::string hash;
};

static void selectCut(const PackedBake& packed, float cx, float cy, float cz, float proj, float znear, float threshold, Selection& cut)
{
	cut = {};
	unsigned long long h = 1469598103934665603ull;
	int cid = 0;
	int scratch = 0;
	for (size_t g = 0; g < packed.bake.groups.size(); ++g)
	{
		const LodGroup& group = packed.bake.groups[g];
		for (size_t c = 0; c < group.clusters.size(); ++c, ++cid)
		{
			const LodCluster& cluster = group.clusters[c];
			bool refinedOk = cluster.refined < 0 || boundsErrorF(packed.bake.groups[size_t(cluster.refined)].simplified, cx, cy, cz, proj, znear) <= threshold;
			bool groupOver = boundsErrorF(group.simplified, cx, cy, cz, proj, znear) > threshold;
			if (!(refinedOk && groupOver))
				continue;
			GpuSelected sel;
			sel.cluster = cid;
			sel.scratch_offset = scratch;
			scratch += packed.clusters[size_t(cid)].vert_count;
			int local_tri = packed.clusters[size_t(cid)].index_count / 3;
			for (int t = 0; t < local_tri; ++t)
			{
				cut.tri_cluster.push_back(int(cut.selected.size()));
				cut.tri_local.push_back(t);
			}
			cut.selected.push_back(sel);
			cut.cluster_ids.push_back(cid);
			cut.triangles += size_t(local_tri);
			cut.vertices += size_t(packed.clusters[size_t(cid)].vert_count);
			h ^= (unsigned long long)cid + 0x9e3779b97f4a7c15ull;
			h *= 1099511628211ull;
		}
	}
	char buf[32];
	snprintf(buf, sizeof(buf), "%016llx", h);
	cut.hash = buf;
}

struct TraceResult
{
	double gpu_ms;
	double frame_ms;
	double mean_tris;
	double mean_clusters;
	int views;
};

struct GpuWork
{
	unsigned int* depth;
	float* screen;
	GpuSelected* selected;
	int* tri_cluster;
	int* tri_local;
	int selected_cap;
	int tri_cap;
	int screen_cap;
};

static void ensureWork(GpuWork& w, int nsel, int ntri, int nscreen)
{
	if (nsel > w.selected_cap)
	{
		cudaFree(w.selected);
		cudaMalloc(&w.selected, size_t(nsel) * sizeof(GpuSelected));
		w.selected_cap = nsel;
	}
	if (ntri > w.tri_cap)
	{
		cudaFree(w.tri_cluster);
		cudaFree(w.tri_local);
		cudaMalloc(&w.tri_cluster, size_t(ntri) * sizeof(int));
		cudaMalloc(&w.tri_local, size_t(ntri) * sizeof(int));
		w.tri_cap = ntri;
	}
	if (nscreen > w.screen_cap)
	{
		cudaFree(w.screen);
		cudaMalloc(&w.screen, size_t(nscreen) * 3 * sizeof(float));
		w.screen_cap = nscreen;
	}
}

static double nowMs()
{
	using clock = std::chrono::steady_clock;
	static const clock::time_point t0 = clock::now();
	return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
}

// Host-side scratch vertex count is stored on Selection::vertices.
static int drawCut(const DeviceBake& dev, const Selection& cut, GpuCamera cam, GpuWork& work, cudaEvent_t start, cudaEvent_t stop, float* gpu_ms)
{
	int nsel = int(cut.selected.size());
	int ntri = int(cut.tri_cluster.size());
	int nscreen = int(cut.vertices);
	ensureWork(work, nsel, ntri, nscreen > 0 ? nscreen : 1);
	if (nsel)
	{
		cudaMemcpy(work.selected, cut.selected.data(), size_t(nsel) * sizeof(GpuSelected), cudaMemcpyHostToDevice);
		cudaMemcpy(work.tri_cluster, cut.tri_cluster.data(), size_t(ntri) * sizeof(int), cudaMemcpyHostToDevice);
		cudaMemcpy(work.tri_local, cut.tri_local.data(), size_t(ntri) * sizeof(int), cudaMemcpyHostToDevice);
	}
	cudaEventRecord(start);
	if (clodGpuClear(work.depth, cam.width * cam.height, 0))
		return 1;
	if (clodGpuTransform(dev.positions, dev.clusters, work.selected, nsel, cam, work.screen, 0))
		return 1;
	if (clodGpuRaster(work.screen, dev.indices, dev.clusters, work.selected, work.tri_cluster, work.tri_local, ntri, cam, work.depth, 0))
		return 1;
	cudaEventRecord(stop);
	cudaEventSynchronize(stop);
	cudaEventElapsedTime(gpu_ms, start, stop);
	return 0;
}

static TraceResult runTrace(const PackedBake& packed, const DeviceBake& dev, const MeshInput& mesh, GpuWork& work, cudaEvent_t start, cudaEvent_t stop, int record_views, FILE* views, const char* asset, const char* variant)
{
	Vec3 center;
	float radius;
	meshBounds(mesh.positions, center, radius);
	std::vector<Vec3> dirs;
	buildIcosahedronDirs(dirs);
	float fovy = kFovyDeg * float(M_PI) / 180.f;
	float proj = 1.f / tanf(fovy * 0.5f);
	float znear = 0.01f * radius;

	TraceResult out = {};
	double t0 = nowMs();
	for (int ti = 0; ti < 3; ++ti)
	{
		float threshold = pixelThreshold(kThresholds[ti]);
		for (int ri = 0; ri < kRadiusCount; ++ri)
		{
			float cam_dist = kRadii[ri] * radius;
			for (int v = 0; v < kViews; ++v)
			{
				Vec3 eye = add(center, scale(dirs[v], cam_dist));
				Selection cut;
				selectCut(packed, eye.x, eye.y, eye.z, proj, znear, threshold, cut);
				GpuCamera cam = {};
				lookAt(eye, center, {0.f, 1.f, 0.f}, cam.view);
				cam.cot_half = proj;
				cam.znear = znear;
				cam.width = kWidth;
				cam.height = kHeight;
				float gpu_ms = 0.f;
				if (drawCut(dev, cut, cam, work, start, stop, &gpu_ms))
				{
					fprintf(stderr, "gpu draw failed\n");
					exit(1);
				}
				out.gpu_ms += gpu_ms;
				out.mean_tris += double(cut.triangles);
				out.mean_clusters += double(cut.selected.size());
				out.views++;
				if (record_views && views)
				{
					fprintf(views, "%s,%s,%d,%.1f,%d,%.6f,%zu,%zu,%s,%.5f\n",
					    asset, variant, v, kRadii[ri], kThresholds[ti], threshold,
					    cut.triangles, cut.selected.size(), cut.hash.c_str(), gpu_ms);
				}
			}
		}
	}
	out.frame_ms = nowMs() - t0;
	if (out.views)
	{
		out.mean_tris /= out.views;
		out.mean_clusters /= out.views;
	}
	return out;
}

static int coveredPixels(GpuWork& work)
{
	std::vector<unsigned int> depth(size_t(kWidth * kHeight));
	cudaMemcpy(depth.data(), work.depth, depth.size() * sizeof(unsigned int), cudaMemcpyDeviceToHost);
	int n = 0;
	for (unsigned int z : depth)
		if (z != 0x7f800000u)
			n++;
	return n;
}

static bool findSwap(const MeshInput& mesh, const clodConfig& cfg, const char* key, RegroupEdit* edit)
{
	LodBake depth0;
	std::string err;
	if (!regroupCaptureDepth0(mesh, cfg, &depth0, &err))
		return false;
	std::vector<LegalMove> moves = regroupEnumerateMoves(mesh, cfg, depth0);
	for (const LegalMove& m : moves)
	{
		if (m.key == key)
		{
			*edit = m.edit;
			return true;
		}
	}
	return false;
}

int main(int argc, char** argv)
{
	std::string outdir = "research/experiments/clod-cut-20261225/gpu";
	std::vector<std::string> objs;
	for (int i = 1; i < argc; ++i)
	{
		if (strcmp(argv[i], "--out") == 0 && i + 1 < argc)
			outdir = argv[++i];
		else if (strcmp(argv[i], "--obj") == 0 && i + 1 < argc)
			objs.push_back(argv[++i]);
		else
		{
			fprintf(stderr, "usage: clusterlod_gpu_bench [--out dir] [--obj path]...\n");
			return 1;
		}
	}
	if (objs.empty())
	{
		objs.push_back("research/meshes/teapot.obj");
		objs.push_back("research/meshes/bunny.obj");
		objs.push_back("research/meshes/spot.obj");
		objs.push_back("research/meshes/dragon.obj");
		objs.push_back("demo/pirate.obj");
	}

	int device = 0;
	cudaDeviceProp prop = {};
	if (cudaGetDeviceProperties(&prop, device) != cudaSuccess)
	{
		fprintf(stderr, "no CUDA device\n");
		return 1;
	}
	printf("gpu %s sm_%d%d mem %zu\n", prop.name, prop.major, prop.minor, size_t(prop.totalGlobalMem));

	mkdirp(outdir);
	FILE* views = fopen((outdir + "/gpu_views.csv").c_str(), "wb");
	FILE* blocks = fopen((outdir + "/gpu_blocks.jsonl").c_str(), "wb");
	FILE* summary = fopen((outdir + "/gpu_summary.csv").c_str(), "wb");
	if (!views || !blocks || !summary)
	{
		fprintf(stderr, "failed to open output\n");
		return 1;
	}
	fprintf(views, "asset,variant,view,radius_mul,thr,threshold,cut_tris,cut_clusters,cut_hash,gpu_ms\n");
	fprintf(summary, "asset,variant,bake_hash,mean_cut_tris,mean_cut_clusters,warmup_gpu_ms,warmup_frame_ms,covered_pixels\n");

	cudaEvent_t ev0, ev1;
	cudaEventCreate(&ev0);
	cudaEventCreate(&ev1);
	GpuWork work = {};
	cudaMalloc(&work.depth, size_t(kWidth * kHeight) * sizeof(unsigned int));

	std::mt19937 rng(20261225);

	for (const std::string& path : objs)
	{
		MeshInput mesh;
		if (!loadObj(path.c_str(), mesh))
		{
			fprintf(stderr, "failed to load %s\n", path.c_str());
			return 1;
		}
		std::string asset = path;
		size_t slash = asset.find_last_of('/');
		if (slash != std::string::npos)
			asset = asset.substr(slash + 1);
		if (asset.size() > 4 && asset.substr(asset.size() - 4) == ".obj")
			asset = asset.substr(0, asset.size() - 4);

		struct Variant
		{
			std::string name;
			LodBake bake;
			int reverse_layout;
		};
		std::vector<Variant> variants;
		clodConfig stock_cfg = clodDefaultConfig(128);

		Variant stock;
		stock.name = "stock";
		stock.bake = regroupBakeStock(mesh, stock_cfg);
		stock.reverse_layout = 0;
		variants.push_back(stock);

		Variant layout;
		layout.name = "stock_layout_reverse";
		layout.bake = stock.bake;
		layout.reverse_layout = 1;
		variants.push_back(layout);

		Variant incumbent;
		incumbent.name = "incumbent";
		incumbent.bake = regroupBakeStock(mesh, incumbentConfig());
		incumbent.reverse_layout = 0;
		variants.push_back(incumbent);

		if (asset == "teapot")
		{
			clodConfig cfg = stock_cfg;
			cfg.partition_size = 24;
			cfg.simplify_ratio = 0.5f;
			Variant cand;
			cand.name = "teapot_p24_r0.5";
			cand.bake = regroupBakeStock(mesh, cfg);
			cand.reverse_layout = 0;
			variants.push_back(cand);
		}
		if (asset == "spot")
		{
			RegroupEdit edit = {};
			const char* key = "swap:4398666e3b64d60f:4e2bf5bdc490d694";
			if (!findSwap(mesh, stock_cfg, key, &edit))
			{
				fprintf(stderr, "spot swap not found\n");
				return 1;
			}
			std::string err;
			Variant cand;
			cand.name = "spot_swap";
			cand.bake = regroupBakeEdited(mesh, stock_cfg, std::vector<RegroupEdit>(1, edit), &err);
			cand.reverse_layout = 0;
			if (cand.bake.groups.empty())
			{
				fprintf(stderr, "spot swap bake failed: %s\n", err.c_str());
				return 1;
			}
			variants.push_back(cand);
		}

		std::vector<PackedBake> packed(variants.size());
		std::vector<DeviceBake> device_bakes(variants.size());
		for (size_t i = 0; i < variants.size(); ++i)
		{
			packBake(variants[i].bake, mesh, variants[i].reverse_layout, packed[i]);
			packed[i].name = variants[i].name;
			uploadBake(packed[i], device_bakes[i]);
			if (packed[i].bake.groups.empty())
			{
				fprintf(stderr, "empty bake %s %s\n", asset.c_str(), variants[i].name.c_str());
				return 1;
			}
		}

		// One recorded trace per variant, including a coverage check on the first view of the last draw.
		for (size_t i = 0; i < variants.size(); ++i)
		{
			for (int w = 0; w < kWarmup; ++w)
				runTrace(packed[i], device_bakes[i], mesh, work, ev0, ev1, 0, NULL, asset.c_str(), variants[i].name.c_str());
			TraceResult warm = runTrace(packed[i], device_bakes[i], mesh, work, ev0, ev1, 1, views, asset.c_str(), variants[i].name.c_str());
			int covered = coveredPixels(work);
			fprintf(summary, "%s,%s,%s,%.3f,%.3f,%.4f,%.4f,%d\n",
			    asset.c_str(), variants[i].name.c_str(), packed[i].hash.c_str(),
			    warm.mean_tris, warm.mean_clusters, warm.gpu_ms, warm.frame_ms, covered);
			fflush(summary);
			printf("%s %s hash %s mean_tris %.1f gpu_ms %.3f frame_ms %.3f covered %d\n",
			    asset.c_str(), variants[i].name.c_str(), packed[i].hash.c_str(),
			    warm.mean_tris, warm.gpu_ms, warm.frame_ms, covered);
			if (covered <= 0)
			{
				fprintf(stderr, "empty coverage for %s %s\n", asset.c_str(), variants[i].name.c_str());
				return 1;
			}
			if (variants[i].reverse_layout)
			{
				// Layout must replay the same selected IDs as stock.
				if (packed[i].hash != packed[0].hash)
				{
					fprintf(stderr, "layout control changed bake hash\n");
					return 1;
				}
			}
		}

		auto timePair = [&](int a, int b, const char* kind, int block, int order_swap) {
			int first = order_swap ? b : a;
			int second = order_swap ? a : b;
			TraceResult rfirst = runTrace(packed[size_t(first)], device_bakes[size_t(first)], mesh, work, ev0, ev1, 0, NULL, asset.c_str(), packed[size_t(first)].name.c_str());
			TraceResult rsecond = runTrace(packed[size_t(second)], device_bakes[size_t(second)], mesh, work, ev0, ev1, 0, NULL, asset.c_str(), packed[size_t(second)].name.c_str());
			const TraceResult& ra = order_swap ? rsecond : rfirst;
			const TraceResult& rb = order_swap ? rfirst : rsecond;
			fprintf(blocks,
			    "{\"asset\":\"%s\",\"kind\":\"%s\",\"block\":%d,\"order_swap\":%d,\"a\":\"%s\",\"b\":\"%s\",\"a_gpu_ms\":%.5f,\"b_gpu_ms\":%.5f,\"a_frame_ms\":%.5f,\"b_frame_ms\":%.5f,\"a_mean_tris\":%.3f,\"b_mean_tris\":%.3f}\n",
			    asset.c_str(), kind, block, order_swap,
			    packed[size_t(a)].name.c_str(), packed[size_t(b)].name.c_str(),
			    ra.gpu_ms, rb.gpu_ms, ra.frame_ms, rb.frame_ms, ra.mean_tris, rb.mean_tris);
			fflush(blocks);
		};

		// Baseline versus baseline noise, then each candidate against stock.
		for (int block = 0; block < kBlocks; ++block)
		{
			int order_swap = int(rng() & 1u);
			timePair(0, 0, "noise", block, order_swap);
		}
		for (size_t i = 1; i < variants.size(); ++i)
		{
			for (int block = 0; block < kBlocks; ++block)
			{
				int order_swap = int(rng() & 1u);
				timePair(0, int(i), "paired", block, order_swap);
			}
		}

		for (size_t i = 0; i < device_bakes.size(); ++i)
			freeBake(device_bakes[i]);
	}

	fclose(views);
	fclose(blocks);
	fclose(summary);
	cudaFree(work.depth);
	cudaFree(work.screen);
	cudaFree(work.selected);
	cudaFree(work.tri_cluster);
	cudaFree(work.tri_local);
	cudaEventDestroy(ev0);
	cudaEventDestroy(ev1);
	printf("wrote %s\n", outdir.c_str());
	return 0;
}
