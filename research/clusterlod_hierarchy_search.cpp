// Discrete clodConfig search over Phase A+B knobs with soft-raster quality gates.
// Research-only; built behind MESHOPT_BUILD_DIFFSIMP.
//
// Search method: nested cartesian grid truncated by --max-candidates.
// Candidate id 0 is always clodDefaultConfig(128). Optional --seed shuffles the rest.
// Optional --timings-json ranks accepted candidates by joint score (frame time + proxy).
// Optional --refine-chain runs Approach 1.5 on a DiffSimp winner.

#define CLUSTERLOD_IMPLEMENTATION
#include "meshoptimizer.h"
#include "clusterlod.h"
#include "clusterlod_chain.h"
#include "clusterlod_diffsimp.h"
#include "clusterlod_loss.h"
#include "clusterlod_curast_hook.h"
#include "clusterlod_quality_gates.h"
#include "diffsimp/src/history_internal.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <map>
#include <random>
#include <string>
#include <utility>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static const int kW = 256;
static const int kH = 256;
static const int kViews = 12;
static const float kFovyDeg = 45.f;

static const int kThresholds[] = {1, 2, 4};
static const int kThresholdCount = 3;

struct EvalCluster
{
	int refined;
	std::vector<unsigned int> indices;
};

struct EvalGroup
{
	int depth;
	clodBounds simplified;
	std::vector<EvalCluster> clusters;
	int snapshot;
};

struct EvalBake
{
	std::vector<EvalGroup> groups;
	std::vector<std::vector<float>> snapshots;
	size_t vertex_count;
};

struct Frame
{
	std::vector<float> depth;
	std::vector<unsigned char> cover;
	std::vector<float> normal;

	Frame() : depth(size_t(kW * kH), 0.f), cover(size_t(kW * kH), 0), normal(size_t(kW * kH * 3), 0.f) {}
};

struct Vec3
{
	float x, y, z;
};

static Vec3 v3(float x, float y, float z)
{
	return {x, y, z};
}

static Vec3 add(Vec3 a, Vec3 b)
{
	return {a.x + b.x, a.y + b.y, a.z + b.z};
}

static Vec3 sub(Vec3 a, Vec3 b)
{
	return {a.x - b.x, a.y - b.y, a.z - b.z};
}

static Vec3 scale(Vec3 a, float s)
{
	return {a.x * s, a.y * s, a.z * s};
}

static float dot(Vec3 a, Vec3 b)
{
	return a.x * b.x + a.y * b.y + a.z * b.z;
}

static Vec3 cross(Vec3 a, Vec3 b)
{
	return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

static float len(Vec3 a)
{
	return sqrtf(dot(a, a));
}

static Vec3 norm(Vec3 a)
{
	float l = len(a);
	if (l <= 0.f)
		return {0, 0, 1};
	return scale(a, 1.f / l);
}

static float boundsError(const clodBounds& bounds, float camera_x, float camera_y, float camera_z, float camera_proj, float camera_znear)
{
	float dx = bounds.center[0] - camera_x, dy = bounds.center[1] - camera_y, dz = bounds.center[2] - camera_z;
	float d = sqrtf(dx * dx + dy * dy + dz * dz) - bounds.radius;
	return bounds.error / (d > camera_znear ? d : camera_znear) * (camera_proj * 0.5f);
}

static int recordBake(void* ctx, clodGroup group, const clodCluster* clusters, size_t cluster_count)
{
	EvalBake* bake = (EvalBake*)ctx;
	int id = int(bake->groups.size());

	EvalGroup rec = {};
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
		bake->snapshots.push_back(snap);
	}

	rec.clusters.resize(cluster_count);
	for (size_t i = 0; i < cluster_count; ++i)
	{
		rec.clusters[i].refined = clusters[i].refined;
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

static void meshBounds(const std::vector<float>& positions, Vec3& center, float& radius)
{
	if (positions.empty())
	{
		center = {0, 0, 0};
		radius = 1.f;
		return;
	}
	float minx = positions[0], maxx = positions[0];
	float miny = positions[1], maxy = positions[1];
	float minz = positions[2], maxz = positions[2];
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

static Vec3 transformPoint(const float m[16], Vec3 p)
{
	return {
	    m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12],
	    m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
	    m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14],
	};
}

struct ScreenVert
{
	float sx, sy, sz;
};

static float edgeFn(float ax, float ay, float bx, float by, float cx, float cy)
{
	return (cx - ax) * (by - ay) - (cy - ay) * (bx - ax);
}

static bool topLeft(float ax, float ay, float bx, float by)
{
	return (by > ay) || (by == ay && bx < ax);
}

static void rasterizeTriangle(Frame& frame, ScreenVert v0, ScreenVert v1, ScreenVert v2, Vec3 faceNormal)
{
	float minx = fminf(v0.sx, fminf(v1.sx, v2.sx));
	float maxx = fmaxf(v0.sx, fmaxf(v1.sx, v2.sx));
	float miny = fminf(v0.sy, fminf(v1.sy, v2.sy));
	float maxy = fmaxf(v0.sy, fmaxf(v1.sy, v2.sy));

	int x0 = (int)floorf(minx);
	int x1 = (int)ceilf(maxx);
	int y0 = (int)floorf(miny);
	int y1 = (int)ceilf(maxy);
	x0 = x0 < 0 ? 0 : x0;
	y0 = y0 < 0 ? 0 : y0;
	x1 = x1 > kW ? kW : x1;
	y1 = y1 > kH ? kH : y1;

	float area = edgeFn(v0.sx, v0.sy, v1.sx, v1.sy, v2.sx, v2.sy);
	if (fabsf(area) < 1e-12f)
		return;

	for (int y = y0; y < y1; ++y)
	{
		float py = (float)y + 0.5f;
		for (int x = x0; x < x1; ++x)
		{
			float px = (float)x + 0.5f;
			float w0 = edgeFn(v1.sx, v1.sy, v2.sx, v2.sy, px, py);
			float w1 = edgeFn(v2.sx, v2.sy, v0.sx, v0.sy, px, py);
			float w2 = edgeFn(v0.sx, v0.sy, v1.sx, v1.sy, px, py);

			bool pass0 = (w0 > 0.f) || (w0 == 0.f && topLeft(v1.sx, v1.sy, v2.sx, v2.sy));
			bool pass1 = (w1 > 0.f) || (w1 == 0.f && topLeft(v2.sx, v2.sy, v0.sx, v0.sy));
			bool pass2 = (w2 > 0.f) || (w2 == 0.f && topLeft(v0.sx, v0.sy, v1.sx, v1.sy));
			if (!(pass0 && pass1 && pass2))
				continue;

			float invA = 1.f / area;
			float b0 = w0 * invA;
			float b1 = w1 * invA;
			float b2 = w2 * invA;
			float z = b0 * v0.sz + b1 * v1.sz + b2 * v2.sz;

			int idx = y * kW + x;
			if (!frame.cover[idx] || z < frame.depth[idx])
			{
				frame.cover[idx] = 1;
				frame.depth[idx] = z;
				frame.normal[idx * 3 + 0] = faceNormal.x;
				frame.normal[idx * 3 + 1] = faceNormal.y;
				frame.normal[idx * 3 + 2] = faceNormal.z;
			}
		}
	}
}

static void rasterizeMesh(const std::vector<float>& positions, const std::vector<unsigned int>& indices, Vec3 eye, Vec3 center, float radius, Frame& frame)
{
	float view[16];
	lookAt(eye, center, {0.f, 1.f, 0.f}, view);

	float fovy = kFovyDeg * (float)M_PI / 180.f;
	float cotHalf = 1.f / tanf(fovy * 0.5f);
	float znear = 0.01f * radius;
	float zfar = 10.f * radius;
	float aspect = 1.f;

	for (size_t i = 0; i + 2 < indices.size(); i += 3)
	{
		Vec3 p[3];
		for (int k = 0; k < 3; ++k)
		{
			unsigned int v = indices[i + k];
			p[k] = {positions[v * 3 + 0], positions[v * 3 + 1], positions[v * 3 + 2]};
		}

		Vec3 e1 = sub(p[1], p[0]);
		Vec3 e2 = sub(p[2], p[0]);
		Vec3 faceNormal = norm(cross(e1, e2));

		ScreenVert sv[3];
		bool ok = true;
		for (int k = 0; k < 3; ++k)
		{
			Vec3 vv = transformPoint(view, p[k]);
			float z = -vv.z;
			if (z <= znear)
			{
				ok = false;
				break;
			}
			float ndcX = (cotHalf / aspect) * vv.x / z;
			float ndcY = cotHalf * vv.y / z;
			if (ndcX < -1.f || ndcX > 1.f || ndcY < -1.f || ndcY > 1.f)
			{
				ok = false;
				break;
			}
			sv[k].sx = (ndcX * 0.5f + 0.5f) * (float)kW;
			sv[k].sy = (1.f - (ndcY * 0.5f + 0.5f)) * (float)kH;
			sv[k].sz = z;
		}
		if (!ok)
			continue;

		rasterizeTriangle(frame, sv[0], sv[1], sv[2], faceNormal);
	}
	(void)zfar;
}

struct Metrics
{
	double iou;
	double depth_mae;
	double normal_deg;
	size_t cut_tris;
};

static Metrics compareFrames(const Frame& ref, const Frame& cut)
{
	size_t inter = 0, uni = 0;
	double depthSum = 0;
	size_t depthCount = 0;
	double normalSum = 0;
	size_t normalCount = 0;

	for (int i = 0; i < kW * kH; ++i)
	{
		bool r = ref.cover[i] != 0;
		bool c = cut.cover[i] != 0;
		if (r || c)
		{
			depthCount++;
			float rd = r ? ref.depth[i] : 0.f;
			float cd = c ? cut.depth[i] : 0.f;
			depthSum += fabsf(rd - cd);
		}
		if (r && c)
		{
			inter++;
			Vec3 rn = {ref.normal[i * 3 + 0], ref.normal[i * 3 + 1], ref.normal[i * 3 + 2]};
			Vec3 cn = {cut.normal[i * 3 + 0], cut.normal[i * 3 + 1], cut.normal[i * 3 + 2]};
			float d = dot(rn, cn);
			d = d < -1.f ? -1.f : (d > 1.f ? 1.f : d);
			normalSum += acosf(d) * (180.f / (float)M_PI);
			normalCount++;
		}
		if (r || c)
			uni++;
	}

	Metrics m = {};
	m.iou = uni ? double(inter) / double(uni) : 1.0;
	m.depth_mae = depthCount ? depthSum / double(depthCount) : 0.0;
	m.normal_deg = normalCount ? normalSum / double(normalCount) : 0.0;
	return m;
}

static void buildIcosahedronDirs(std::vector<Vec3>& dirs)
{
	float t = (1.f + sqrtf(5.f)) * 0.5f;
	float raw[12][3] = {
	    {0, 1, t}, {0, 1, -t}, {0, -1, t}, {0, -1, -t},
	    {1, t, 0}, {1, -t, 0}, {-1, t, 0}, {-1, -t, 0},
	    {t, 0, 1}, {t, 0, -1}, {-t, 0, 1}, {-t, 0, -1},
	};
	dirs.resize(12);
	for (int i = 0; i < 12; ++i)
		dirs[i] = norm(v3(raw[i][0], raw[i][1], raw[i][2]));
}

static void buildCutIndices(const EvalBake& bake, float cx, float cy, float cz, float proj, float znear, float threshold, std::vector<unsigned int>& cutIndices)
{
	cutIndices.clear();
	for (size_t g = 0; g < bake.groups.size(); ++g)
	{
		const EvalGroup& group = bake.groups[g];
		for (size_t c = 0; c < group.clusters.size(); ++c)
		{
			const EvalCluster& cluster = group.clusters[c];
			bool refinedOk = cluster.refined < 0 || boundsError(bake.groups[size_t(cluster.refined)].simplified, cx, cy, cz, proj, znear) <= threshold;
			bool groupOver = boundsError(group.simplified, cx, cy, cz, proj, znear) > threshold;
			if (refinedOk && groupOver)
				cutIndices.insert(cutIndices.end(), cluster.indices.begin(), cluster.indices.end());
		}
	}
}

struct CutGeom
{
	std::vector<float> positions;
	std::vector<unsigned int> indices;
};

static CutGeom assembleCutWithSnapshots(const EvalBake& bake, const std::vector<float>& original, float cx, float cy, float cz, float proj, float znear, float threshold)
{
	std::vector<unsigned int> cutIndices;
	buildCutIndices(bake, cx, cy, cz, proj, znear, threshold, cutIndices);

	std::vector<float> positions = original;
	for (size_t g = 0; g < bake.groups.size(); ++g)
	{
		const EvalGroup& group = bake.groups[g];
		if (group.snapshot < 0)
			continue;
		const std::vector<float>& snap = bake.snapshots[size_t(group.snapshot)];
		for (size_t c = 0; c < group.clusters.size(); ++c)
		{
			bool refinedOk = group.clusters[c].refined < 0 || boundsError(bake.groups[size_t(group.clusters[c].refined)].simplified, cx, cy, cz, proj, znear) <= threshold;
			bool groupOver = boundsError(group.simplified, cx, cy, cz, proj, znear) > threshold;
			if (!(refinedOk && groupOver))
				continue;
			for (unsigned int idx : group.clusters[c].indices)
			{
				positions[idx * 3 + 0] = snap[idx * 3 + 0];
				positions[idx * 3 + 1] = snap[idx * 3 + 1];
				positions[idx * 3 + 2] = snap[idx * 3 + 2];
			}
		}
	}

	CutGeom out;
	out.positions = std::move(positions);
	out.indices = std::move(cutIndices);
	return out;
}

static float pixelThreshold(int pixels)
{
	return float(pixels) * 1e-3f;
}

static Metrics evalBakeAgainstRef(const std::vector<float>& original, const std::vector<unsigned int>& indices, const EvalBake& bake, float threshold,
    double* out_view_iou = NULL)
{
	Vec3 center;
	float radius;
	meshBounds(original, center, radius);

	std::vector<Vec3> dirs;
	buildIcosahedronDirs(dirs);

	float fovy = kFovyDeg * (float)M_PI / 180.f;
	float proj = 1.f / tanf(fovy * 0.5f);
	float znear = 0.01f * radius;
	float camDist = 2.5f * radius;

	double iouSum = 0, depthSum = 0, normalSum = 0;
	size_t cut_tris = 0;

	for (int v = 0; v < kViews; ++v)
	{
		Vec3 eye = add(center, scale(dirs[v], camDist));
		Frame ref;
		rasterizeMesh(original, indices, eye, center, radius, ref);

		CutGeom cut = assembleCutWithSnapshots(bake, original, eye.x, eye.y, eye.z, proj, znear, threshold);
		if (v == 0)
			cut_tris = cut.indices.size() / 3;

		Frame cutFrame;
		if (!cut.indices.empty())
			rasterizeMesh(cut.positions, cut.indices, eye, center, radius, cutFrame);

		Metrics m = compareFrames(ref, cutFrame);
		iouSum += m.iou;
		depthSum += m.depth_mae;
		normalSum += m.normal_deg;
		if (out_view_iou)
			out_view_iou[v] = m.iou;
	}

	Metrics out = {};
	out.iou = iouSum / double(kViews);
	out.depth_mae = depthSum / double(kViews);
	out.normal_deg = normalSum / double(kViews);
	out.cut_tris = cut_tris;
	return out;
}

static EvalBake runBakeConfig(const std::vector<float>& positions, const std::vector<unsigned int>& indices, clodConfig config, bool use_diffsimp, std::vector<diffsimp_History*>* histories = NULL)
{
	clodMesh mesh = {};
	mesh.indices = indices.data();
	mesh.index_count = indices.size();
	mesh.vertex_count = positions.size() / 3;
	mesh.vertex_positions = positions.data();
	mesh.vertex_positions_stride = sizeof(float) * 3;

	clodDiffsimpContext diff_ctx = {};
	if (use_diffsimp)
	{
		diff_ctx.snap_to_survivor = 0;
		diff_ctx.group_histories = histories;
		clodUseDiffsimp(&config, &diff_ctx);
	}

	EvalBake bake = {};
	bake.vertex_count = mesh.vertex_count;
	clodBuild(config, mesh, &bake, recordBake);
	return bake;
}

struct SearchKnobs
{
	size_t partition_size;
	bool partition_spatial;
	bool partition_sort;
	int partition_repair_passes;
	size_t max_triangles;
	bool cluster_spatial;
	float cluster_fill_weight;
	float cluster_split_factor;
	float simplify_ratio;
	float simplify_threshold;
	float simplify_error_merge_previous;
	float simplify_error_merge_additive;
};

static SearchKnobs defaultKnobs()
{
	clodConfig c = clodDefaultConfig(128);
	SearchKnobs k = {};
	k.partition_size = c.partition_size;
	k.partition_spatial = c.partition_spatial;
	k.partition_sort = c.partition_sort;
	k.partition_repair_passes = c.partition_repair_passes;
	k.max_triangles = c.max_triangles;
	k.cluster_spatial = c.cluster_spatial;
	k.cluster_fill_weight = c.cluster_fill_weight;
	k.cluster_split_factor = c.cluster_split_factor;
	k.simplify_ratio = c.simplify_ratio;
	k.simplify_threshold = c.simplify_threshold;
	k.simplify_error_merge_previous = c.simplify_error_merge_previous;
	k.simplify_error_merge_additive = c.simplify_error_merge_additive;
	return k;
}

static clodConfig knobsToConfig(const SearchKnobs& k)
{
	clodConfig c = clodDefaultConfig(k.max_triangles);
	c.partition_size = k.partition_size;
	c.partition_spatial = k.partition_spatial;
	c.partition_sort = k.partition_sort;
	c.partition_repair_passes = k.partition_repair_passes;
	c.cluster_spatial = k.cluster_spatial;
	c.cluster_fill_weight = k.cluster_fill_weight;
	c.cluster_split_factor = k.cluster_split_factor;
	c.simplify_ratio = k.simplify_ratio;
	c.simplify_threshold = k.simplify_threshold;
	c.simplify_error_merge_previous = k.simplify_error_merge_previous;
	c.simplify_error_merge_additive = k.simplify_error_merge_additive;
	return c;
}

static bool knobsEqual(const SearchKnobs& a, const SearchKnobs& b)
{
	auto feq = [](float x, float y) { return fabsf(x - y) < 1e-6f; };
	return a.partition_size == b.partition_size && a.partition_spatial == b.partition_spatial &&
	       a.partition_sort == b.partition_sort && a.partition_repair_passes == b.partition_repair_passes &&
	       a.max_triangles == b.max_triangles && a.cluster_spatial == b.cluster_spatial &&
	       feq(a.cluster_fill_weight, b.cluster_fill_weight) &&
	       feq(a.cluster_split_factor, b.cluster_split_factor) && feq(a.simplify_ratio, b.simplify_ratio) &&
	       feq(a.simplify_threshold, b.simplify_threshold) &&
	       feq(a.simplify_error_merge_previous, b.simplify_error_merge_previous) &&
	       feq(a.simplify_error_merge_additive, b.simplify_error_merge_additive);
}

static bool isPhaseAB(const char* phase)
{
	return strcmp(phase, "A") == 0 || strcmp(phase, "B") == 0 || strcmp(phase, "AB") == 0;
}

static bool isPhaseStructural(const char* phase)
{
	return strcmp(phase, "C") == 0 || strcmp(phase, "D") == 0 || strcmp(phase, "G") == 0 ||
	       strcmp(phase, "CD") == 0 || strcmp(phase, "CDG") == 0 || strcmp(phase, "CB") == 0 ||
	       strcmp(phase, "R") == 0 || strcmp(phase, "F") == 0;
}

// Round-two Track C / near-miss parents used as recovery seeds (R/F/CB).
static void pushRecoveryParents(std::vector<SearchKnobs>& parents)
{
	SearchKnobs def = defaultKnobs();
	auto add = [&](size_t mt, bool spatial, float fill, float split, size_t part = 16) {
		SearchKnobs k = def;
		k.max_triangles = mt;
		k.cluster_spatial = spatial;
		k.cluster_fill_weight = spatial ? fill : 0.f;
		k.cluster_split_factor = split;
		k.partition_size = part;
		parents.push_back(k);
	};
	// Stock Track C speed frontier (~2928 cut tris @ thr2)
	add(96, true, 0.5f, 2.0f);
	add(64, true, 0.5f, 2.0f);
	add(64, true, 0.9f, 2.0f);
	// Stock near-miss Q1 (~3592): max_triangles=64, non-spatial
	add(64, false, 0.f, 2.0f);
	// DiffSimp Track C Q1/Q2 parents (~2924–2926)
	add(128, true, 0.5f, 4.0f);
	add(128, true, 0.5f, 2.0f);
	add(64, true, 0.9f, 2.0f);
	add(64, true, 0.5f, 2.0f);
	add(96, true, 0.5f, 2.0f);
}

static void crossSimplifyError(const SearchKnobs& base, std::vector<SearchKnobs>& grid,
    const float* ratios, size_t n_ratios, const float* merge_prev, size_t n_mp, const float* merge_add, size_t n_ma)
{
	for (size_t ri = 0; ri < n_ratios; ++ri)
		for (size_t mpi = 0; mpi < n_mp; ++mpi)
			for (size_t mai = 0; mai < n_ma; ++mai)
			{
				SearchKnobs k = base;
				k.simplify_ratio = ratios[ri];
				k.simplify_error_merge_previous = merge_prev[mpi];
				k.simplify_error_merge_additive = merge_add[mai];
				grid.push_back(k);
			}
}

// Track C: alternative clustering (matched partition defaults).
// Track D: group partitioning (matched cluster/simplify defaults).
// Track G: local one-factor repair around defaults (matched controls for D1 parents).
// Track CB: clustering parents × simplify/error recovery (matched triangle-budget axis via ratio).
// Track R: recovery neighborhood around round-two Q1/Q2 Track C parents.
// Track F: error-recalibration only on fixed structural parents (no dishonest metadata edits).
static std::vector<SearchKnobs> generateGrid(const char* phase)
{
	const size_t part_sizes[] = {8, 16, 24};
	const bool part_spatial[] = {true, false};
	const size_t max_tris[] = {64, 128};
	const float fill_spatial[] = {0.f, 0.5f};
	const float ratios[] = {0.4f, 0.5f, 0.6f};
	const float thresholds[] = {0.85f};
	const float merge_prev[] = {1.0f, 1.25f};
	const float merge_add[] = {0.0f, 0.1f};

	const bool doA = strcmp(phase, "A") == 0 || strcmp(phase, "AB") == 0;
	const bool doB = strcmp(phase, "B") == 0 || strcmp(phase, "AB") == 0;
	const bool doC = strcmp(phase, "C") == 0 || strcmp(phase, "CD") == 0 || strcmp(phase, "CDG") == 0;
	const bool doD = strcmp(phase, "D") == 0 || strcmp(phase, "CD") == 0 || strcmp(phase, "CDG") == 0;
	const bool doG = strcmp(phase, "G") == 0 || strcmp(phase, "CDG") == 0;
	const bool doCB = strcmp(phase, "CB") == 0;
	const bool doR = strcmp(phase, "R") == 0;
	const bool doF = strcmp(phase, "F") == 0;

	SearchKnobs def = defaultKnobs();
	std::vector<SearchKnobs> grid;

	if (doCB || doR || doF)
	{
		std::vector<SearchKnobs> parents;
		pushRecoveryParents(parents);
		if (doCB)
		{
			const float cb_ratios[] = {0.4f, 0.5f, 0.55f, 0.6f};
			const float cb_mp[] = {1.0f, 1.15f, 1.25f, 1.5f, 2.0f};
			const float cb_ma[] = {0.0f, 0.05f, 0.1f, 0.2f};
			// Prefer aggressive clustering bases (spatial) for CB recovery.
			for (const SearchKnobs& p : parents)
			{
				if (!p.cluster_spatial && p.max_triangles != 64)
					continue;
				crossSimplifyError(p, grid, cb_ratios, sizeof(cb_ratios) / sizeof(cb_ratios[0]), cb_mp,
				    sizeof(cb_mp) / sizeof(cb_mp[0]), cb_ma, sizeof(cb_ma) / sizeof(cb_ma[0]));
			}
		}
		if (doR)
		{
			const float r_ratios[] = {0.4f, 0.5f, 0.55f, 0.6f};
			const float r_mp[] = {1.0f, 1.1f, 1.25f, 1.5f, 2.0f};
			const float r_ma[] = {0.0f, 0.05f, 0.1f, 0.2f};
			const size_t r_parts[] = {12, 16, 20, 24};
			for (const SearchKnobs& p : parents)
			{
				crossSimplifyError(p, grid, r_ratios, sizeof(r_ratios) / sizeof(r_ratios[0]), r_mp,
				    sizeof(r_mp) / sizeof(r_mp[0]), r_ma, sizeof(r_ma) / sizeof(r_ma[0]));
				for (size_t ps : r_parts)
				{
					if (ps == p.partition_size)
						continue;
					SearchKnobs k = p;
					k.partition_size = ps;
					// Keep default simplify; partition-only local repair around parent.
					grid.push_back(k);
					k.simplify_error_merge_previous = 1.25f;
					grid.push_back(k);
					k.simplify_error_merge_previous = 1.5f;
					k.simplify_error_merge_additive = 0.1f;
					grid.push_back(k);
				}
			}
		}
		if (doF)
		{
			const float f_mp[] = {1.0f, 1.1f, 1.25f, 1.5f, 1.75f, 2.0f, 2.5f, 3.0f};
			const float f_ma[] = {0.0f, 0.02f, 0.05f, 0.1f, 0.15f, 0.2f, 0.3f};
			for (const SearchKnobs& p : parents)
				for (float mp : f_mp)
					for (float ma : f_ma)
					{
						SearchKnobs k = p;
						k.simplify_error_merge_previous = mp;
						k.simplify_error_merge_additive = ma;
						grid.push_back(k);
					}
		}
		return grid;
	}

	if (doC || doD || doG)
	{
		if (doC)
		{
			const size_t c_max_tris[] = {64, 96, 128};
			const float c_fill[] = {0.f, 0.3f, 0.5f, 0.9f};
			const float c_split[] = {1.0f, 2.0f, 4.0f};
			for (size_t mt : c_max_tris)
				for (int cs = 0; cs < 2; ++cs)
				{
					bool spatial = cs != 0;
					for (float fill : c_fill)
					{
						if (!spatial && fill != 0.f)
							continue;
						for (float split : c_split)
						{
							SearchKnobs k = def;
							k.max_triangles = mt;
							k.cluster_spatial = spatial;
							k.cluster_fill_weight = spatial ? fill : 0.f;
							k.cluster_split_factor = split;
							grid.push_back(k);
						}
					}
				}
		}
		if (doD)
		{
			const size_t d_part[] = {4, 8, 12, 16, 24, 32};
			for (size_t ps : d_part)
				for (int psp = 0; psp < 2; ++psp)
					for (int psort = 0; psort < 2; ++psort)
					{
						SearchKnobs k = def;
						k.partition_size = ps;
						k.partition_spatial = psp != 0;
						k.partition_sort = psort != 0;
						grid.push_back(k);
					}
		}
		if (doG)
		{
			// Local one-knob repairs around stock defaults (matched control = id0 default).
			const size_t g_part[] = {8, 12, 16, 20, 24};
			for (size_t ps : g_part)
			{
				SearchKnobs k = def;
				k.partition_size = ps;
				grid.push_back(k);
			}
			for (int psp = 0; psp < 2; ++psp)
			{
				SearchKnobs k = def;
				k.partition_spatial = psp != 0;
				grid.push_back(k);
			}
			for (int psort = 0; psort < 2; ++psort)
			{
				SearchKnobs k = def;
				k.partition_sort = psort != 0;
				grid.push_back(k);
			}
			for (size_t mt : {size_t(64), size_t(96), size_t(128)})
			{
				SearchKnobs k = def;
				k.max_triangles = mt;
				grid.push_back(k);
			}
			for (int cs = 0; cs < 2; ++cs)
			{
				SearchKnobs k = def;
				k.cluster_spatial = cs != 0;
				k.cluster_fill_weight = cs ? 0.5f : 0.f;
				grid.push_back(k);
			}
			for (float fill : {0.f, 0.3f, 0.5f, 0.9f})
			{
				SearchKnobs k = def;
				k.cluster_spatial = true;
				k.cluster_fill_weight = fill;
				grid.push_back(k);
			}
			for (float split : {1.0f, 2.0f, 4.0f})
			{
				SearchKnobs k = def;
				k.cluster_split_factor = split;
				grid.push_back(k);
			}
			for (float r : {0.4f, 0.5f, 0.6f})
			{
				SearchKnobs k = def;
				k.simplify_ratio = r;
				grid.push_back(k);
			}
			for (float mp : {1.0f, 1.25f, 1.5f})
			{
				SearchKnobs k = def;
				k.simplify_error_merge_previous = mp;
				grid.push_back(k);
			}
			for (float ma : {0.0f, 0.05f, 0.1f})
			{
				SearchKnobs k = def;
				k.simplify_error_merge_additive = ma;
				grid.push_back(k);
			}
		}
		return grid;
	}

	std::vector<SearchKnobs> a_cfgs;
	if (doA)
	{
		for (size_t ps : part_sizes)
			for (bool psp : part_spatial)
				for (size_t mt : max_tris)
					for (int cs = 0; cs < 2; ++cs)
					{
						bool spatial = cs != 0;
						int nfill = spatial ? 2 : 1;
						for (int fi = 0; fi < nfill; ++fi)
						{
							SearchKnobs k = def;
							k.partition_size = ps;
							k.partition_spatial = psp;
							k.max_triangles = mt;
							k.cluster_spatial = spatial;
							k.cluster_fill_weight = spatial ? fill_spatial[fi] : 0.f;
							a_cfgs.push_back(k);
						}
					}
	}
	else
		a_cfgs.push_back(def);

	if (doB)
	{
		for (const SearchKnobs& base : a_cfgs)
			for (float r : ratios)
				for (float t : thresholds)
					for (float mp : merge_prev)
						for (float ma : merge_add)
						{
							SearchKnobs k = base;
							k.simplify_ratio = r;
							k.simplify_threshold = t;
							k.simplify_error_merge_previous = mp;
							k.simplify_error_merge_additive = ma;
							grid.push_back(k);
						}
	}
	else
		grid = a_cfgs;

	return grid;
}

static std::vector<SearchKnobs> generateCandidates(const char* phase, int max_candidates, bool seed_set, unsigned seed)
{
	SearchKnobs def = defaultKnobs();
	std::vector<SearchKnobs> grid = generateGrid(phase);

	if (seed_set)
	{
		std::mt19937 rng(seed);
		std::shuffle(grid.begin(), grid.end(), rng);
	}

	std::vector<SearchKnobs> result;
	result.push_back(def);
	for (const SearchKnobs& k : grid)
	{
		if (knobsEqual(k, def))
			continue;
		result.push_back(k);
		if (max_candidates > 0 && int(result.size()) >= max_candidates)
			break;
	}
	return result;
}

struct FloorMetrics
{
	bool present;
	double iou;
	double depth_mae;
	double normal_deg;
	size_t cut_tris;
	bool has_hausdorff;
	double hausdorff;
};

struct Floors
{
	std::string schema;
	// mesh -> method -> thr -> metrics
	std::map<std::string, std::map<std::string, std::map<int, FloorMetrics>>> meshes;
};

enum class JType
{
	Null,
	Bool,
	Number,
	String,
	Object,
	Array
};

struct JVal
{
	JType type = JType::Null;
	bool b = false;
	double n = 0;
	std::string s;
	std::vector<JVal> arr;
	std::vector<std::pair<std::string, JVal>> obj;

	const JVal* get(const char* key) const
	{
		if (type != JType::Object)
			return NULL;
		for (const auto& kv : obj)
			if (kv.first == key)
				return &kv.second;
		return NULL;
	}
};

struct JParser
{
	const char* p;
	const char* end;
	std::string err;

	explicit JParser(const std::string& text) : p(text.c_str()), end(text.c_str() + text.size()) {}

	void skip()
	{
		while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r'))
			p++;
	}

	bool match(char c)
	{
		skip();
		if (p < end && *p == c)
		{
			p++;
			return true;
		}
		return false;
	}

	bool parse(JVal& out)
	{
		skip();
		if (p >= end)
		{
			err = "unexpected end";
			return false;
		}
		if (*p == 'n')
		{
			if (end - p >= 4 && strncmp(p, "null", 4) == 0)
			{
				p += 4;
				out = JVal();
				return true;
			}
			err = "bad null";
			return false;
		}
		if (*p == 't' || *p == 'f')
		{
			if (end - p >= 4 && strncmp(p, "true", 4) == 0)
			{
				p += 4;
				out.type = JType::Bool;
				out.b = true;
				return true;
			}
			if (end - p >= 5 && strncmp(p, "false", 5) == 0)
			{
				p += 5;
				out.type = JType::Bool;
				out.b = false;
				return true;
			}
			err = "bad bool";
			return false;
		}
		if (*p == '"')
		{
			p++;
			out.type = JType::String;
			while (p < end && *p != '"')
			{
				if (*p == '\\' && p + 1 < end)
				{
					p++;
					char c = *p++;
					if (c == 'n')
						out.s.push_back('\n');
					else if (c == 't')
						out.s.push_back('\t');
					else
						out.s.push_back(c);
				}
				else
					out.s.push_back(*p++);
			}
			if (p >= end || *p != '"')
			{
				err = "unterminated string";
				return false;
			}
			p++;
			return true;
		}
		if (*p == '{')
		{
			p++;
			out.type = JType::Object;
			skip();
			if (match('}'))
				return true;
			for (;;)
			{
				JVal key;
				if (!parse(key) || key.type != JType::String)
				{
					err = "object key";
					return false;
				}
				if (!match(':'))
				{
					err = "missing colon";
					return false;
				}
				JVal val;
				if (!parse(val))
					return false;
				out.obj.emplace_back(key.s, std::move(val));
				skip();
				if (match('}'))
					return true;
				if (!match(','))
				{
					err = "object comma";
					return false;
				}
			}
		}
		if (*p == '[')
		{
			p++;
			out.type = JType::Array;
			skip();
			if (match(']'))
				return true;
			for (;;)
			{
				JVal val;
				if (!parse(val))
					return false;
				out.arr.push_back(std::move(val));
				skip();
				if (match(']'))
					return true;
				if (!match(','))
				{
					err = "array comma";
					return false;
				}
			}
		}
		if (*p == '-' || (*p >= '0' && *p <= '9'))
		{
			char* ep = NULL;
			out.type = JType::Number;
			out.n = strtod(p, &ep);
			if (ep == p)
			{
				err = "bad number";
				return false;
			}
			p = ep;
			return true;
		}
		err = "unexpected token";
		return false;
	}
};

static bool loadFloors(const char* path, Floors& floors, std::string& err)
{
	FILE* f = fopen(path, "rb");
	if (!f)
	{
		err = std::string("failed to open floors json: ") + path;
		return false;
	}
	fseek(f, 0, SEEK_END);
	long sz = ftell(f);
	fseek(f, 0, SEEK_SET);
	if (sz < 0)
	{
		fclose(f);
		err = "failed to read floors json";
		return false;
	}
	std::string text(size_t(sz), '\0');
	if (sz && fread(&text[0], 1, size_t(sz), f) != size_t(sz))
	{
		fclose(f);
		err = "failed to read floors json";
		return false;
	}
	fclose(f);

	JParser parser(text);
	JVal root;
	if (!parser.parse(root) || root.type != JType::Object)
	{
		err = parser.err.empty() ? "floors json is not an object" : parser.err;
		return false;
	}

	if (const JVal* schema = root.get("schema"))
	{
		if (schema->type == JType::String)
			floors.schema = schema->s;
	}

	const JVal* meshes = root.get("meshes");
	if (!meshes || meshes->type != JType::Object)
	{
		err = "floors json missing meshes object";
		return false;
	}

	for (const auto& mesh_kv : meshes->obj)
	{
		if (mesh_kv.second.type != JType::Object)
			continue;
		for (const auto& method_kv : mesh_kv.second.obj)
		{
			if (method_kv.second.type != JType::Object)
				continue;
			double method_hausdorff = 0;
			bool method_has_hausdorff = false;
			if (const JVal* dm = method_kv.second.get("depth_matched"))
			{
				if (dm->type == JType::Object)
				{
					if (const JVal* h = dm->get("hausdorff"))
					{
						if (h->type == JType::Number)
						{
							method_has_hausdorff = true;
							method_hausdorff = h->n;
						}
					}
				}
			}
			for (const auto& thr_kv : method_kv.second.obj)
			{
				if (thr_kv.first == "depth_matched")
					continue;
				int thr = atoi(thr_kv.first.c_str());
				if (thr_kv.second.type != JType::Object)
					continue;
				FloorMetrics m = {};
				m.present = true;
				if (const JVal* iou = thr_kv.second.get("iou"))
					if (iou->type == JType::Number)
						m.iou = iou->n;
				if (const JVal* d = thr_kv.second.get("depth_mae"))
					if (d->type == JType::Number)
						m.depth_mae = d->n;
				if (const JVal* n = thr_kv.second.get("normal_deg"))
					if (n->type == JType::Number)
						m.normal_deg = n->n;
				if (const JVal* c = thr_kv.second.get("cut_tris"))
					if (c->type == JType::Number)
						m.cut_tris = size_t(llround(c->n));
				if (const JVal* h = thr_kv.second.get("hausdorff"))
				{
					if (h->type == JType::Number)
					{
						m.has_hausdorff = true;
						m.hausdorff = h->n;
					}
				}
				else if (method_has_hausdorff && thr == 2)
				{
					m.has_hausdorff = true;
					m.hausdorff = method_hausdorff;
				}
				floors.meshes[mesh_kv.first][method_kv.first][thr] = m;
			}
		}
	}
	return true;
}

static FloorMetrics lookupFloor(const Floors& floors, const std::string& mesh, const std::string& method, int thr)
{
	auto mi = floors.meshes.find(mesh);
	if (mi == floors.meshes.end())
		return FloorMetrics();
	auto me = mi->second.find(method);
	if (me == mi->second.end())
		return FloorMetrics();
	auto ti = me->second.find(thr);
	if (ti == me->second.end())
		return FloorMetrics();
	return ti->second;
}

struct IngestedTiming
{
	bool has_cut;
	bool has_curast;
	bool has_full;
	double cut_ms;
	double curast_ms;
	double full_ms;
};

static bool jNumber(const JVal* v, double& out)
{
	if (!v || v->type != JType::Number)
		return false;
	out = v->n;
	return true;
}

static bool ingestFrameTiming(const JVal& obj, std::map<std::string, IngestedTiming>& out)
{
	if (obj.type != JType::Object)
		return false;
	const JVal* cut_id = obj.get("cut_id");
	if (!cut_id || cut_id->type != JType::String || cut_id->s.empty())
		return false;

	IngestedTiming t = {};
	double n = 0;
	if (jNumber(obj.get("cut_assemble_ms"), n))
	{
		t.has_cut = true;
		t.cut_ms = n;
	}
	if (jNumber(obj.get("curast_visbuffer_pipeline_ms"), n))
	{
		t.has_curast = true;
		t.curast_ms = n;
	}
	if (jNumber(obj.get("full_frame_ms"), n))
	{
		t.has_full = true;
		t.full_ms = n;
	}
	else if (t.has_cut && t.has_curast)
	{
		t.has_full = true;
		t.full_ms = t.cut_ms + t.curast_ms;
	}
	if (!t.has_cut && !t.has_curast && !t.has_full)
		return false;
	out[cut_id->s] = t;
	return true;
}

static void ingestTimingTree(const JVal& root, std::map<std::string, IngestedTiming>& out)
{
	if (root.type != JType::Object)
		return;
	if (const JVal* timings = root.get("timings"))
	{
		if (timings->type == JType::Array)
			for (const JVal& item : timings->arr)
				ingestTimingTree(item, out);
	}
	if (const JVal* timing = root.get("timing"))
		ingestTimingTree(*timing, out);
	ingestFrameTiming(root, out);
}

static bool readFileText(const char* path, std::string& text, std::string& err)
{
	FILE* f = fopen(path, "rb");
	if (!f)
	{
		err = std::string("failed to open ") + path;
		return false;
	}
	fseek(f, 0, SEEK_END);
	long sz = ftell(f);
	fseek(f, 0, SEEK_SET);
	if (sz < 0)
	{
		fclose(f);
		err = std::string("failed to read ") + path;
		return false;
	}
	text.assign(size_t(sz), '\0');
	if (sz && fread(&text[0], 1, size_t(sz), f) != size_t(sz))
	{
		fclose(f);
		err = std::string("failed to read ") + path;
		return false;
	}
	fclose(f);
	return true;
}

static bool ingestTimingFile(const char* path, std::map<std::string, IngestedTiming>& out, std::string& err)
{
	std::string text;
	if (!readFileText(path, text, err))
		return false;
	JParser parser(text);
	JVal root;
	if (!parser.parse(root) || root.type != JType::Object)
	{
		err = parser.err.empty() ? std::string("timings json is not an object: ") + path : parser.err;
		return false;
	}
	ingestTimingTree(root, out);
	return true;
}

static void collectTimingJsonFiles(const std::string& path, std::vector<std::string>& files)
{
	namespace fs = std::filesystem;
	std::error_code ec;
	if (fs::is_regular_file(path, ec))
	{
		files.push_back(path);
		return;
	}
	if (!fs::is_directory(path, ec))
		return;
	for (fs::directory_iterator it(path, ec); it != fs::directory_iterator() && !ec; it.increment(ec))
	{
		const fs::path& p = it->path();
		if (it->is_directory(ec))
		{
			if (p.filename() == "cuts")
				collectTimingJsonFiles(p.string(), files);
			continue;
		}
		if (it->is_regular_file(ec) && p.extension() == ".json")
			files.push_back(p.string());
	}
}

static bool loadTimingsPath(const char* path, std::map<std::string, IngestedTiming>& out, std::string& err)
{
	namespace fs = std::filesystem;
	std::error_code ec;
	if (!fs::exists(path, ec))
	{
		err = std::string("timings path not found: ") + path;
		return false;
	}
	std::vector<std::string> files;
	collectTimingJsonFiles(path, files);
	if (files.empty())
	{
		err = std::string("no json files under timings path: ") + path;
		return false;
	}
	for (const std::string& file : files)
	{
		std::string file_err;
		if (!ingestTimingFile(file.c_str(), out, file_err))
		{
			fprintf(stderr, "warning: skip timings file %s (%s)\n", file.c_str(), file_err.c_str());
			continue;
		}
	}
	return true;
}

struct MeshData
{
	std::string name;
	std::string path;
	std::vector<float> positions;
	std::vector<unsigned int> indices;
};

static std::string meshStem(const std::string& path)
{
	size_t slash = path.find_last_of("/\\");
	std::string base = slash == std::string::npos ? path : path.substr(slash + 1);
	size_t dot = base.find_last_of('.');
	if (dot != std::string::npos)
		base = base.substr(0, dot);
	return base;
}

static void splitPaths(const char* spec, std::vector<std::string>& out)
{
	std::string s(spec);
	size_t start = 0;
	while (start <= s.size())
	{
		size_t comma = s.find(',', start);
		std::string part = s.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
		if (!part.empty())
			out.push_back(part);
		if (comma == std::string::npos)
			break;
		start = comma + 1;
	}
}

static std::string jsonEscape(const std::string& in)
{
	std::string o;
	o.reserve(in.size());
	for (char c : in)
	{
		if (c == '"' || c == '\\')
		{
			o.push_back('\\');
			o.push_back(c);
		}
		else if (c == '\n')
			o += "\\n";
		else
			o.push_back(c);
	}
	return o;
}

static std::string tryGitSha()
{
	FILE* f = popen("git rev-parse HEAD 2>/dev/null", "r");
	if (!f)
		return "";
	char buf[128] = {};
	if (!fgets(buf, sizeof(buf), f))
	{
		pclose(f);
		return "";
	}
	pclose(f);
	size_t n = strlen(buf);
	while (n && (buf[n - 1] == '\n' || buf[n - 1] == '\r'))
		buf[--n] = 0;
	return buf;
}

struct PackedCut
{
	std::vector<float> positions;
	std::vector<unsigned int> indices;
};

static PackedCut packCut(const CutGeom& cut)
{
	PackedCut packed;
	if (cut.indices.empty())
		return packed;
	size_t vcount = cut.positions.size() / 3;
	std::vector<int> remap(vcount, -1);
	packed.indices.reserve(cut.indices.size());
	for (unsigned int src : cut.indices)
	{
		if (src >= vcount)
			continue;
		if (remap[src] < 0)
		{
			remap[src] = int(packed.positions.size() / 3);
			packed.positions.push_back(cut.positions[src * 3 + 0]);
			packed.positions.push_back(cut.positions[src * 3 + 1]);
			packed.positions.push_back(cut.positions[src * 3 + 2]);
		}
		packed.indices.push_back(unsigned(remap[src]));
	}
	return packed;
}

struct ThrMetrics
{
	Metrics m;
	bool has_hausdorff;
	float hausdorff;
	// Per-view IoU (kViews) when collected; used for Q1/Q2 tail caps.
	bool has_view_iou;
	double view_iou[12];
	double d_iou;      // floor.iou - candidate.iou (positive = worse)
	double d_depth;    // candidate - floor (positive = worse)
	double d_normal;   // candidate - floor (positive = worse)
	bool has_deltas;
};

struct MeshResult
{
	std::string name;
	ThrMetrics thr[3];
	int stuck_groups;
	int nonroot_groups;
	double stuck_rate;
};

struct CandidateGates
{
	bool dagOk;
	bool seamsUnmoved;
	bool stuck_rate;
	bool appearance;
	bool hausdorff;
};

// Quality tracks (CLOD Autoresearch §03). Official accepted flag remains Q0-only.
// Q0 = strict floors unchanged. Q1/Q2 = discovery envelopes; never replace Q0.
struct QualityTrackInfo
{
	std::string track; // Q0 | Q1 | Q2 | beyond | invalid
	bool hard_valid;   // dag/seams/stuck/finite
	bool q0;           // == accepted (strict appearance)
	bool q1;           // within q1_eps IoU + depth/normal slack_mult + tails
	bool q2;           // within q2_eps IoU envelope (+ Q2 tails); may fail depth/normal
	double max_d_iou;  // worst mean-view IoU regression across mesh×thr
	double max_view_d_iou; // worst single-view IoU regression (thr=2 when available)
	double p95_view_d_iou; // approx 95th pct paired view regression (thr=2)
	double q1_depth_slack_mult;  // discovery axis (1/2/4); does not affect Q0
	double q1_normal_slack_mult;
	double max_depth_slack_mult_needed;  // max over mesh×thr of excess/base_slack
	double max_normal_slack_mult_needed;
	bool q1_at_1x;
	bool q1_at_2x;
	bool q1_at_4x;
	std::string note;
};

struct CandidateResult
{
	int id;
	SearchKnobs knobs;
	std::string method;
	bool accepted;
	std::string reject_reason;
	CandidateGates gates;
	QualityTrackInfo quality;
	double score_mean_cut_tris_thr2;
	bool has_score_joint;
	double score_joint;
	std::string timing_coverage; // full|partial|none
	bool has_cut_ms;
	bool has_curast_ms;
	bool has_total_ms;
	double mean_cut_ms;
	double mean_curast_ms;
	double mean_total_ms;
	std::vector<MeshResult> meshes;
};

struct RefineChainJson
{
	bool enabled;
	int steps;
	int passes;
	float lr_scale;
	bool applied;
	std::string skip_reason;
	float L_before;
	float L_after;
	bool has_loss;
	Metrics metrics_before[3];
	Metrics metrics_after[3];
	bool has_metrics;
	size_t cut_tris_thr2_before;
	size_t cut_tris_thr2_after;
	bool has_gates_ok;
	bool gates_ok;
	std::string gates_fail_reason;
};

static const int kRefineLossRes = 16;
static const float kRefineLrFrac = 0.005f;

static void appendCluster(const float* pos, size_t vertex_count, const std::vector<unsigned int>& indices, std::vector<int>& local, std::vector<float>& packed, std::vector<unsigned int>& out)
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

static void expandGroupSphere(EvalGroup& group, const float* p)
{
	float dx = p[0] - group.simplified.center[0];
	float dy = p[1] - group.simplified.center[1];
	float dz = p[2] - group.simplified.center[2];
	float dist = sqrtf(dx * dx + dy * dy + dz * dz);
	if (dist > group.simplified.radius)
		group.simplified.radius = dist;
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
	appendCluster(pre_pos.data(), vertex_count, pre_idx, local, packed, src);
	local.assign(vertex_count, -1);
	appendCluster(post_pos.data(), vertex_count, post_idx, local, packed, dst);
	if (src.empty() || dst.empty())
		return 0.f;

	clodMesh mesh = {};
	mesh.vertex_positions = packed.data();
	mesh.vertex_count = packed.size() / 3;
	mesh.vertex_positions_stride = sizeof(float) * 3;
	return clodSimplifyError(&mesh, src.data(), src.size(), dst.data(), dst.size());
}

static CutGeom assembleDepthCut(const EvalBake& bake, const std::vector<float>& original, int depth)
{
	CutGeom out;
	for (size_t g = 0; g < bake.groups.size(); ++g)
	{
		const EvalGroup& group = bake.groups[g];
		if (group.depth != depth)
			continue;
		const std::vector<float>& pos = (group.snapshot >= 0) ? bake.snapshots[size_t(group.snapshot)] : original;
		std::vector<int> local(bake.vertex_count, -1);
		for (size_t c = 0; c < group.clusters.size(); ++c)
			appendCluster(pos.data(), bake.vertex_count, group.clusters[c].indices, local, out.positions, out.indices);
	}
	return out;
}

static float depthCutHausdorff(const EvalBake& bake, const std::vector<float>& original, const std::vector<unsigned int>& indices, int depth)
{
	CutGeom cut = assembleDepthCut(bake, original, depth);
	if (cut.indices.empty())
		return 0.f;

	std::vector<float> packed = original;
	std::vector<unsigned int> src = indices;
	size_t offset = packed.size() / 3;
	packed.insert(packed.end(), cut.positions.begin(), cut.positions.end());
	std::vector<unsigned int> dst(cut.indices.size());
	for (size_t i = 0; i < cut.indices.size(); ++i)
		dst[i] = cut.indices[i] + unsigned(offset);

	clodMesh mesh = {};
	mesh.vertex_positions = packed.data();
	mesh.vertex_count = packed.size() / 3;
	mesh.vertex_positions_stride = sizeof(float) * 3;
	return clodSimplifyError(&mesh, src.data(), src.size(), dst.data(), dst.size());
}

static int bakeMaxDepth(const EvalBake& bake)
{
	int max_depth = 0;
	for (size_t g = 0; g < bake.groups.size(); ++g)
		if (bake.groups[g].depth > max_depth)
			max_depth = bake.groups[g].depth;
	return max_depth;
}

static void fillBakeGateViews(const EvalBake& bake, std::vector<QualityGateGroupView>& groups, std::vector<std::vector<QualityGateClusterView>>& cluster_store)
{
	groups.resize(bake.groups.size());
	cluster_store.resize(bake.groups.size());
	for (size_t g = 0; g < bake.groups.size(); ++g)
	{
		cluster_store[g].resize(bake.groups[g].clusters.size());
		for (size_t c = 0; c < bake.groups[g].clusters.size(); ++c)
		{
			cluster_store[g][c].refined = bake.groups[g].clusters[c].refined;
			cluster_store[g][c].indices = bake.groups[g].clusters[c].indices.empty() ? NULL : bake.groups[g].clusters[c].indices.data();
			cluster_store[g][c].index_count = bake.groups[g].clusters[c].indices.size();
		}
		groups[g].depth = bake.groups[g].depth;
		groups[g].error = bake.groups[g].simplified.error;
		groups[g].snapshot = bake.groups[g].snapshot;
		groups[g].clusters = cluster_store[g].empty() ? NULL : cluster_store[g].data();
		groups[g].cluster_count = cluster_store[g].size();
	}
}

static QualityGateStuckStats bakeStuckStats(const EvalBake& bake)
{
	std::vector<float> errors(bake.groups.size());
	for (size_t g = 0; g < bake.groups.size(); ++g)
		errors[g] = bake.groups[g].simplified.error;
	return qualityGateStuckStats(errors.empty() ? NULL : errors.data(), errors.size());
}

static double percentileSorted(std::vector<double>& vals, double p)
{
	if (vals.empty())
		return 0.0;
	std::sort(vals.begin(), vals.end());
	if (vals.size() == 1)
		return vals[0];
	double idx = p * double(vals.size() - 1);
	size_t lo = size_t(idx);
	size_t hi = lo + 1 < vals.size() ? lo + 1 : lo;
	double frac = idx - double(lo);
	return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

// Classify Q0/Q1/Q2 without mutating the official accepted (Q0) gate.
// Spec §03: Q1 default ε-IoU absolute; depth/normal use explicit slack multipliers (1/2/4×).
// Q2 allows larger IoU envelope; depth/normal violations stay diagnostic but can sit in Q2 archive.
static void classifyQualityTracks(CandidateResult& cand, const Floors& floors, double q1_eps, double q2_eps,
    double q1_depth_slack_mult, double q1_normal_slack_mult)
{
	cand.quality = {};
	cand.quality.hard_valid = cand.gates.dagOk && cand.gates.seamsUnmoved && cand.gates.stuck_rate;
	cand.quality.q0 = cand.accepted;
	cand.quality.max_d_iou = 0.0;
	cand.quality.max_view_d_iou = 0.0;
	cand.quality.p95_view_d_iou = 0.0;
	cand.quality.q1_depth_slack_mult = q1_depth_slack_mult;
	cand.quality.q1_normal_slack_mult = q1_normal_slack_mult;
	cand.quality.max_depth_slack_mult_needed = 0.0;
	cand.quality.max_normal_slack_mult_needed = 0.0;
	cand.quality.q1_at_1x = false;
	cand.quality.q1_at_2x = false;
	cand.quality.q1_at_4x = false;

	if (!cand.quality.hard_valid)
	{
		cand.quality.track = "invalid";
		cand.quality.note = "hard structural gate failed";
		return;
	}

	bool depth_normal_ok_1x = true;
	bool depth_normal_ok_2x = true;
	bool depth_normal_ok_4x = true;
	bool depth_normal_ok_req = true;
	bool appearance_present = true;
	std::vector<double> view_regressions;
	double max_d_iou = 0.0;
	double max_view = 0.0;
	double max_depth_mult = 0.0;
	double max_normal_mult = 0.0;

	for (const MeshResult& mr : cand.meshes)
	{
		for (int ti = 0; ti < kThresholdCount; ++ti)
		{
			int thr = kThresholds[ti];
			FloorMetrics floor = lookupFloor(floors, mr.name, cand.method, thr);
			if (!floor.present)
			{
				appearance_present = false;
				continue;
			}
			const ThrMetrics& tm = mr.thr[ti];
			double d_iou = floor.iou - tm.m.iou;
			if (d_iou > max_d_iou)
				max_d_iou = d_iou;

			double d_mult = qualityGateMinFloorMult(tm.m.depth_mae, floor.depth_mae, kQualityGateDepthSlack);
			double n_mult = qualityGateMinFloorMult(tm.m.normal_deg, floor.normal_deg, kQualityGateNormalSlack);
			if (d_mult > max_depth_mult)
				max_depth_mult = d_mult;
			if (n_mult > max_normal_mult)
				max_normal_mult = n_mult;

			if (!qualityGateDepthMaeOkMult(tm.m.depth_mae, floor.depth_mae, 1.0) ||
			    !qualityGateNormalDegOkMult(tm.m.normal_deg, floor.normal_deg, 1.0))
				depth_normal_ok_1x = false;
			if (!qualityGateDepthMaeOkMult(tm.m.depth_mae, floor.depth_mae, 2.0) ||
			    !qualityGateNormalDegOkMult(tm.m.normal_deg, floor.normal_deg, 2.0))
				depth_normal_ok_2x = false;
			if (!qualityGateDepthMaeOkMult(tm.m.depth_mae, floor.depth_mae, 4.0) ||
			    !qualityGateNormalDegOkMult(tm.m.normal_deg, floor.normal_deg, 4.0))
				depth_normal_ok_4x = false;
			if (!qualityGateDepthMaeOkMult(tm.m.depth_mae, floor.depth_mae, q1_depth_slack_mult) ||
			    !qualityGateNormalDegOkMult(tm.m.normal_deg, floor.normal_deg, q1_normal_slack_mult))
				depth_normal_ok_req = false;

			if (thr == 2 && tm.has_view_iou)
			{
				for (int v = 0; v < kViews; ++v)
				{
					double d = floor.iou - tm.view_iou[v];
					if (d < 0.0)
						d = 0.0;
					view_regressions.push_back(d);
					if (d > max_view)
						max_view = d;
				}
			}
		}
	}

	cand.quality.max_d_iou = max_d_iou;
	cand.quality.max_view_d_iou = max_view;
	cand.quality.max_depth_slack_mult_needed = max_depth_mult;
	cand.quality.max_normal_slack_mult_needed = max_normal_mult;
	if (!view_regressions.empty())
		cand.quality.p95_view_d_iou = percentileSorted(view_regressions, 0.95);

	if (!appearance_present)
	{
		cand.quality.track = "beyond";
		cand.quality.note = "missing floors";
		return;
	}

	// Tail caps: Q1 uses 2ε (p95) and 4ε (worst view); Q2 uses 0.06 / 0.12.
	const bool q1_tail_ok = view_regressions.empty() ||
	    (cand.quality.p95_view_d_iou <= 2.0 * q1_eps && cand.quality.max_view_d_iou <= 4.0 * q1_eps);
	const bool q2_tail_ok = view_regressions.empty() ||
	    (cand.quality.p95_view_d_iou <= 0.06 && cand.quality.max_view_d_iou <= 0.12);
	const bool iou_q1_ok = (max_d_iou <= q1_eps + 1e-12) && q1_tail_ok;

	cand.quality.q1_at_1x = iou_q1_ok && depth_normal_ok_1x;
	cand.quality.q1_at_2x = iou_q1_ok && depth_normal_ok_2x;
	cand.quality.q1_at_4x = iou_q1_ok && depth_normal_ok_4x;
	cand.quality.q1 = iou_q1_ok && depth_normal_ok_req;
	// Q2: IoU envelope + tails; depth/normal may fail (diagnostic still reported via gates).
	cand.quality.q2 = (max_d_iou <= q2_eps + 1e-12) && q2_tail_ok;

	if (cand.quality.q0)
	{
		cand.quality.track = "Q0";
		cand.quality.q1 = true;
		cand.quality.q2 = true;
		cand.quality.q1_at_1x = true;
		cand.quality.q1_at_2x = true;
		cand.quality.q1_at_4x = true;
		cand.quality.note = "strict gate pass";
	}
	else if (cand.quality.q1)
	{
		cand.quality.track = "Q1";
		cand.quality.q2 = true;
		char note[160];
		snprintf(note, sizeof(note), "discovery envelope (depth×%.3g normal×%.3g)",
		    q1_depth_slack_mult, q1_normal_slack_mult);
		cand.quality.note = note;
	}
	else if (cand.quality.q2)
	{
		cand.quality.track = "Q2";
		cand.quality.note = depth_normal_ok_req ? "broad IoU envelope" : "broad IoU envelope; depth/normal diagnostic fail";
	}
	else
	{
		cand.quality.track = "beyond";
		cand.quality.note = "outside Q2 envelope or tail caps";
	}
}

static void rejectCandidate(CandidateResult& cand, const std::string& reason)
{
	if (cand.accepted)
	{
		cand.accepted = false;
		cand.reject_reason = reason;
	}
}

static void updateChainDagErrors(
    EvalBake& bake,
    const std::vector<clodGroupRecord>& records,
    const std::vector<float>& final_positions,
    float merge_prev,
    float merge_add)
{
	const size_t G = bake.groups.size();
	for (size_t g = 0; g < G; ++g)
	{
		EvalGroup& group = bake.groups[g];
		if (group.snapshot >= 0)
		{
			const std::vector<float>& snap = bake.snapshots[size_t(group.snapshot)];
			for (size_t ci = 0; ci < group.clusters.size(); ++ci)
				for (size_t k = 0; k < group.clusters[ci].indices.size(); ++k)
				{
					unsigned int vi = group.clusters[ci].indices[k];
					if (vi < bake.vertex_count)
						expandGroupSphere(group, &snap[vi * 3]);
				}
		}

		if (!(group.simplified.error < 1e20f))
			continue;

		float children = 0.f;
		for (size_t ci = 0; ci < group.clusters.size(); ++ci)
		{
			int refined = group.clusters[ci].refined;
			if (refined >= 0 && size_t(refined) < G)
				children = std::max(children, bake.groups[size_t(refined)].simplified.error);
		}

		if (g < records.size() && records[g].history && group.snapshot >= 0)
		{
			const diffsimp_History* h = records[g].history;
			const std::vector<float>& pre = bake.snapshots[size_t(group.snapshot)];
			const std::vector<float>& post = (g + 1 < G && bake.groups[g + 1].snapshot >= 0)
			                                     ? bake.snapshots[size_t(bake.groups[g + 1].snapshot)]
			                                     : final_positions;
			float err = groupHistoryHausdorff(pre, h->original_indices, post, h->final_indices, bake.vertex_count);
			group.simplified.error = std::max(children * merge_prev, err) + err * merge_add;
		}
		else if (children * merge_prev > group.simplified.error)
		{
			group.simplified.error = children * merge_prev;
		}
	}
}

struct ChainCutEntry
{
	int group;
	unsigned int vertex;
};

struct ChainCutTarget
{
	int depth;
	std::vector<ChainCutEntry> verts;
	std::vector<unsigned int> indices;
};

struct ChainLossContext
{
	const std::vector<ChainCutTarget>* targets;
	const std::vector<float>* ref_positions;
	const std::vector<unsigned int>* ref_indices;
	const std::vector<ClodLossRay>* rays;
	const std::vector<ClodRayHit>* ref_hits;
	size_t vertex_count;
};

static float evalChainMultiCutLoss(
    void* ctx,
    const float* const* snapshots,
    size_t group_count,
    float* const* g_groups)
{
	ChainLossContext* lc = (ChainLossContext*)ctx;
	if (!lc || !lc->targets || lc->targets->empty() || !snapshots)
		return 0.f;

	const float weight = 1.f / float(lc->targets->size());
	double total_loss = 0.0;

	for (size_t ti = 0; ti < lc->targets->size(); ++ti)
	{
		const ChainCutTarget& target = (*lc->targets)[ti];
		if (target.indices.empty())
			continue;

		const size_t nv = target.verts.size();
		std::vector<float> pos(nv * 3);
		for (size_t i = 0; i < nv; ++i)
		{
			int g = target.verts[i].group;
			unsigned int v = target.verts[i].vertex;
			const float* src = (g >= 0 && size_t(g) < group_count && snapshots[g]) ? snapshots[g] : lc->ref_positions->data();
			pos[3 * i + 0] = src[3 * v + 0];
			pos[3 * i + 1] = src[3 * v + 1];
			pos[3 * i + 2] = src[3 * v + 2];
		}

		std::vector<float> grad;
		float* grad_ptr = NULL;
		if (g_groups)
		{
			grad.assign(nv * 3, 0.f);
			grad_ptr = grad.data();
		}

		float l = clodAppearanceLossRays(
		    pos.data(), nv, target.indices.data(), target.indices.size(),
		    lc->ref_positions->data(), lc->ref_indices->data(), lc->ref_indices->size(),
		    lc->rays->data(), int(lc->rays->size()), grad_ptr, lc->ref_hits->data());
		total_loss += double(weight) * double(l);

		if (g_groups)
		{
			for (size_t i = 0; i < nv; ++i)
			{
				int g = target.verts[i].group;
				unsigned int v = target.verts[i].vertex;
				if (g < 0 || size_t(g) >= group_count || !g_groups[g] || v >= lc->vertex_count)
					continue;
				g_groups[g][3 * v + 0] += weight * grad[3 * i + 0];
				g_groups[g][3 * v + 1] += weight * grad[3 * i + 1];
				g_groups[g][3 * v + 2] += weight * grad[3 * i + 2];
			}
		}
	}

	return float(total_loss);
}

static void destroyHistories(std::vector<diffsimp_History*>& histories)
{
	for (size_t i = 0; i < histories.size(); ++i)
		diffsimp_historyDestroy(histories[i]);
	histories.clear();
}

// Approach 1.5 on a frozen DiffSimp DAG (eval refineChainMesh, winner knobs).
static bool refineChainOnBake(
    const MeshData& mesh,
    const SearchKnobs& knobs,
    int steps,
    float lr_scale,
    float& L_before,
    float& L_after,
    Metrics after_thr[3])
{
	if (steps < 0)
		steps = 0;
	if (!(lr_scale > 0.f))
		lr_scale = 1.f;

	clodConfig cfg = knobsToConfig(knobs);
	std::vector<diffsimp_History*> histories;
	EvalBake forward = runBakeConfig(mesh.positions, mesh.indices, cfg, true, &histories);
	const size_t nv = mesh.positions.size() / 3;
	const size_t G = forward.groups.size();

	std::vector<int> depths(G);
	std::vector<float> errors(G);
	int max_depth = 0;
	for (size_t g = 0; g < G; ++g)
	{
		depths[g] = forward.groups[g].depth;
		errors[g] = forward.groups[g].simplified.error;
		if (depths[g] > max_depth)
			max_depth = depths[g];
	}

	std::vector<clodGroupRecord> records(G);
	clodChainBindHistories(records.data(), depths.data(), errors.data(), G, histories.data(), histories.size(), nv);

	std::vector<ChainCutTarget> targets;
	int max_opt_depth = std::min(3, max_depth);
	for (int d = 1; d <= max_opt_depth; ++d)
	{
		ChainCutTarget target = {};
		target.depth = d;
		for (size_t g = 0; g < G; ++g)
		{
			if (forward.groups[g].depth != d)
				continue;
			std::vector<int> local(nv, -1);
			for (size_t c = 0; c < forward.groups[g].clusters.size(); ++c)
			{
				const std::vector<unsigned int>& idx = forward.groups[g].clusters[c].indices;
				for (size_t i = 0; i + 2 < idx.size(); i += 3)
				{
					unsigned int tri[3];
					bool ok = true;
					for (int k = 0; k < 3; ++k)
					{
						unsigned int v = idx[i + k];
						if (v >= nv)
						{
							ok = false;
							break;
						}
						if (local[v] < 0)
						{
							local[v] = int(target.verts.size());
							ChainCutEntry e = {int(g), v};
							target.verts.push_back(e);
						}
						tri[k] = unsigned(local[v]);
					}
					if (!ok)
						continue;
					target.indices.push_back(tri[0]);
					target.indices.push_back(tri[1]);
					target.indices.push_back(tri[2]);
				}
			}
		}
		if (!target.indices.empty())
			targets.push_back(std::move(target));
	}

	Vec3 center;
	float radius;
	meshBounds(mesh.positions, center, radius);

	std::vector<Vec3> dirs;
	buildIcosahedronDirs(dirs);
	float cam_dist = 2.5f * radius;
	std::vector<ClodLossRay> rays;
	for (int v = 0; v < kViews; ++v)
	{
		Vec3 eye = add(center, scale(dirs[size_t(v)], cam_dist));
		ClodLossCamera cam = {};
		cam.eye[0] = eye.x;
		cam.eye[1] = eye.y;
		cam.eye[2] = eye.z;
		cam.center[0] = center.x;
		cam.center[1] = center.y;
		cam.center[2] = center.z;
		cam.up[0] = 0.f;
		cam.up[1] = 1.f;
		cam.up[2] = 0.f;
		cam.fovy_deg = kFovyDeg;
		cam.resolution = kRefineLossRes;
		size_t base = rays.size();
		rays.resize(base + size_t(kRefineLossRes * kRefineLossRes));
		int n = clodLossWriteCameraRays(&cam, rays.data() + base, kRefineLossRes * kRefineLossRes);
		rays.resize(base + size_t(n));
	}

	std::vector<ClodRayHit> ref_hits(rays.size());
	if (!rays.empty())
		clodAppearanceReference(mesh.positions.data(), mesh.indices.data(), mesh.indices.size(), rays.data(), int(rays.size()), ref_hits.data());

	std::vector<unsigned int> pos_remap(nv);
	meshopt_generatePositionRemap(pos_remap.data(), mesh.positions.data(), nv, sizeof(float) * 3);

	diffsimp_Mesh orig_mesh = {};
	orig_mesh.indices = mesh.indices.data();
	orig_mesh.index_count = mesh.indices.size();
	orig_mesh.vertex_positions = mesh.positions.data();
	orig_mesh.vertex_count = nv;
	orig_mesh.vertex_positions_stride = sizeof(float) * 3;

	ChainLossContext lctx = {};
	lctx.targets = &targets;
	lctx.ref_positions = &mesh.positions;
	lctx.ref_indices = &mesh.indices;
	lctx.rays = &rays;
	lctx.ref_hits = &ref_hits;
	lctx.vertex_count = nv;

	clodChainOptimizeConfig ocfg = clodChainOptimizeDefaultConfig(steps, kRefineLrFrac * lr_scale * radius);
	ocfg.max_vertex_step = 0.02f * lr_scale * radius;
	ocfg.anchor_weight = 0.f;
	ocfg.max_backtracks = 6;
	ocfg.replay_parents = 1;

	std::vector<float> base_pos = mesh.positions;
	std::vector<std::vector<float>> opt_snaps(G, std::vector<float>(nv * 3, 0.f));
	std::vector<float*> opt_snap_ptrs(G);
	for (size_t g = 0; g < G; ++g)
		opt_snap_ptrs[g] = opt_snaps[g].data();

	clodChainOptimizeStats stats = clodChainOptimize(
	    base_pos.data(),
	    G ? opt_snap_ptrs.data() : NULL,
	    records.data(),
	    G,
	    &orig_mesh,
	    NULL,
	    pos_remap.data(),
	    evalChainMultiCutLoss,
	    &lctx,
	    &ocfg);

	L_before = stats.loss_initial;
	L_after = stats.loss_final;

	EvalBake refined = forward;
	std::vector<float> final_pos(nv * 3, 0.f);
	clodChainReplay(G ? opt_snap_ptrs.data() : NULL, final_pos.data(), base_pos.data(), records.data(), G, nv);
	for (size_t g = 0; g < G; ++g)
		if (refined.groups[g].snapshot >= 0)
			refined.snapshots[size_t(refined.groups[g].snapshot)] = opt_snaps[g];

	updateChainDagErrors(refined, records, final_pos, cfg.simplify_error_merge_previous, cfg.simplify_error_merge_additive);

	for (int ti = 0; ti < kThresholdCount; ++ti)
		after_thr[ti] = evalBakeAgainstRef(mesh.positions, mesh.indices, refined, pixelThreshold(kThresholds[ti]));

	destroyHistories(histories);
	return true;
}

static void applyTimingsToCandidate(
    CandidateResult& cand,
    const std::vector<MeshData>& meshes,
    const std::map<std::string, IngestedTiming>& timings,
    double alpha,
    double beta,
    bool timings_present)
{
	cand.timing_coverage = "none";
	cand.has_score_joint = false;
	cand.score_joint = 0;
	cand.has_cut_ms = cand.has_curast_ms = cand.has_total_ms = false;
	cand.mean_cut_ms = cand.mean_curast_ms = cand.mean_total_ms = 0;
	if (!timings_present || meshes.empty())
		return;

	int expected = int(meshes.size());
	int hits = 0;
	double cut_sum = 0, curast_sum = 0, full_sum = 0;
	int cut_n = 0, curast_n = 0, full_n = 0;

	for (const MeshData& mesh : meshes)
	{
		CurastCutDump dump = {};
		dump.mesh = mesh.name.c_str();
		dump.method = cand.method.c_str();
		dump.config_id = cand.id;
		dump.thr_px = 2;
		std::string cut_id = curastMakeCutId(dump);
		auto it = timings.find(cut_id);
		if (it == timings.end() || !it->second.has_full)
			continue;
		hits++;
		const IngestedTiming& t = it->second;
		if (t.has_cut)
		{
			cut_sum += t.cut_ms;
			cut_n++;
		}
		if (t.has_curast)
		{
			curast_sum += t.curast_ms;
			curast_n++;
		}
		full_sum += t.full_ms;
		full_n++;
	}

	if (hits == 0)
		cand.timing_coverage = "none";
	else if (hits >= expected)
		cand.timing_coverage = "full";
	else
		cand.timing_coverage = "partial";

	if (cut_n)
	{
		cand.has_cut_ms = true;
		cand.mean_cut_ms = cut_sum / double(cut_n);
	}
	if (curast_n)
	{
		cand.has_curast_ms = true;
		cand.mean_curast_ms = curast_sum / double(curast_n);
	}
	if (full_n)
	{
		cand.has_total_ms = true;
		cand.mean_total_ms = full_sum / double(full_n);
		// Joint ranking only when thr=2 timings cover every searched mesh.
		// Partial coverage still reports mean_total_ms but must not invent score_joint.
		if (cand.timing_coverage == "full")
		{
			cand.has_score_joint = true;
			cand.score_joint = alpha * cand.mean_total_ms + beta * cand.score_mean_cut_tris_thr2;
		}
	}
}

static bool loadKnobsJson(const char* path, std::vector<SearchKnobs>& out, std::string& err)
{
	std::string text;
	if (!readFileText(path, text, err))
		return false;
	JParser parser(text);
	JVal root;
	if (!parser.parse(root))
	{
		err = parser.err.empty() ? "knobs-json parse failed" : parser.err;
		return false;
	}
	const JVal* arr = &root;
	if (root.type == JType::Object)
	{
		if (const JVal* configs = root.get("configs"))
			arr = configs;
		else if (const JVal* knobs = root.get("knobs"))
			arr = knobs;
		else
		{
			err = "knobs-json object needs configs/knobs array";
			return false;
		}
	}
	if (arr->type != JType::Array)
	{
		err = "knobs-json must be an array or {configs:[...]}";
		return false;
	}
	out.clear();
	for (const JVal& item : arr->arr)
	{
		if (item.type != JType::Object)
		{
			err = "knobs-json entry must be object";
			return false;
		}
		SearchKnobs k = defaultKnobs();
		auto readNum = [&](const char* key, bool& present, double& dst) {
			present = false;
			if (const JVal* v = item.get(key))
			{
				double x;
				if (jNumber(v, x))
				{
					present = true;
					dst = x;
				}
			}
		};
		auto boolean = [&](const char* key, bool& dst) {
			if (const JVal* v = item.get(key))
			{
				if (v->type == JType::Bool)
					dst = v->b;
				else
				{
					double x;
					if (jNumber(v, x))
						dst = x != 0.0;
				}
			}
		};
		bool present = false;
		double tmp = 0;
		readNum("partition_size", present, tmp);
		if (present)
			k.partition_size = size_t(tmp);
		boolean("partition_spatial", k.partition_spatial);
		boolean("partition_sort", k.partition_sort);
		readNum("max_triangles", present, tmp);
		if (present)
			k.max_triangles = size_t(tmp);
		boolean("cluster_spatial", k.cluster_spatial);
		readNum("cluster_fill_weight", present, tmp);
		if (present)
			k.cluster_fill_weight = float(tmp);
		readNum("cluster_split_factor", present, tmp);
		if (present)
			k.cluster_split_factor = float(tmp);
		readNum("simplify_ratio", present, tmp);
		if (present)
			k.simplify_ratio = float(tmp);
		readNum("simplify_threshold", present, tmp);
		if (present)
			k.simplify_threshold = float(tmp);
		readNum("simplify_error_merge_previous", present, tmp);
		if (present)
			k.simplify_error_merge_previous = float(tmp);
		readNum("simplify_error_merge_additive", present, tmp);
		if (present)
			k.simplify_error_merge_additive = float(tmp);
		readNum("partition_repair_passes", present, tmp);
		if (present)
			k.partition_repair_passes = int(tmp);
		out.push_back(k);
	}
	return true;
}

static void usage()
{
	fprintf(stderr,
	    "usage: clusterlod_hierarchy_search --obj path[,path...] [--obj path] --method stock|diffsimp|both\n"
	    "       --phase A|B|AB|C|D|G|CD|CDG|CB|R|F --floors-json path --out-json path [--max-candidates N] [--seed N]\n"
	    "       [--knobs-json path] [--export-cut-dir path] [--timings-json path] [--alpha A] [--beta B] [--timings-required]\n"
	    "       [--refine-chain] [--refine-steps N] [--refine-passes N] [--refine-lr-scale S] [--refine-on q0|q1|q2]\n"
	    "       [--q1-eps E] [--q2-eps E] [--q1-depth-slack-mult M] [--q1-normal-slack-mult M]\n"
	    "\n"
	    "Search method: nested cartesian grid truncated by --max-candidates.\n"
	    "Candidate id 0 is always clodDefaultConfig(128). Optional --seed shuffles the remaining grid.\n"
	    "--knobs-json replaces the phase grid with an explicit config list (default still prepended).\n"
	    "\n"
	    "Phase A (outer to inner): partition_size {8,16,24}, partition_spatial {true,false},\n"
	    "  max_triangles {64,128} (max_vertices=max_triangles, min_triangles=max_triangles/3),\n"
	    "  cluster_spatial {false,true}, cluster_fill_weight {0.0,0.5} when spatial.\n"
	    "Phase B: simplify_ratio {0.4,0.5,0.6}, simplify_threshold {0.85},\n"
	    "  simplify_error_merge_previous {1.0,1.25}, simplify_error_merge_additive {0.0,0.1}.\n"
	    "AB = A x B (A outer). Default --method both, --phase AB.\n"
	    "Phase C (alt clustering, matched partition/simplify defaults): max_triangles {64,96,128},\n"
	    "  cluster_spatial, cluster_fill_weight {0,0.3,0.5,0.9}, cluster_split_factor {1,2,4}.\n"
	    "Phase D (group partitioning, matched cluster/simplify defaults): partition_size {4..32},\n"
	    "  partition_spatial, partition_sort.\n"
	    "Phase G (local one-knob repair around defaults; use with DiffSimp --refine-on q1|q2 for D1).\n"
	    "Phase CB: Track C parents × simplify/error recovery (matched-budget axis via simplify_ratio).\n"
	    "Phase R: recovery neighborhood around round-two Q1/Q2 Track C / near-miss parents.\n"
	    "Phase F: error-recalibration sweep on fixed structural parents (conservative merge knobs).\n"
	    "CD / CDG combine structural tracks.\n"
	    "\n"
	    "Quality gates (reject_reason prefixes dagOk:/seamsUnmoved:/stuck_rate:/iou:/depth_mae:/normal_deg:/hausdorff:):\n"
	    "  Official Q0 appearance @ thr 1/2/4 vs floors: iou >= floor - 1e-4, depth_mae <= floor + 1e-5,\n"
	    "    normal_deg <= floor + 1e-3. Missing floor rejects with appearance:. Q0 never uses slack mults.\n"
	    "Reject candidate if any gate fails on any requested mesh/thr. Official accepted == Q0 only.\n"
	    "Proxy score: mean cut_tris at thr=2 (always). Rank accepted by ascending proxy as best_proxy.\n"
	    "\n"
	    "Quality tracks (CLOD Autoresearch §03; do not replace Q0):\n"
	    "  Q0 = accepted (strict floors). Q1 = hard-valid + mean IoU regression <= --q1-eps (default 0.005)\n"
	    "    + depth/normal <= floor * --q1-*-slack-mult + numeric gate slack; tails p95<=2ε / worst<=4ε.\n"
	    "    Slack mults default 1.0 (= official floors); probe 1 / 2 / 4. JSON reports q1_at_1x/2x/4x.\n"
	    "  Q2 = hard-valid + mean IoU regression <= --q2-eps (default 0.030); tails 0.06/0.12.\n"
	    "  beyond/invalid = outside envelopes or hard-fail.\n"
	    "\n"
	    "--timings-json / --refine-chain: see prior docs; --refine-on q0|q1|q2 picks DiffSimp parent.\n"
	    "--refine-passes repeats Approach 1.5 with the same steps (schedule exploration).\n"
	    "--refine-lr-scale scales step size / max vertex move (default 1.0; try 0.25–0.5 for gentler recovery).\n");
}

int main(int argc, char** argv)
{
	std::vector<std::string> obj_specs;
	const char* method_arg = "both";
	const char* phase = "AB";
	const char* floors_path = NULL;
	const char* out_json = NULL;
	const char* export_cut_dir = NULL;
	const char* timings_path = NULL;
	const char* knobs_json_path = NULL;
	int max_candidates = 0;
	bool seed_set = false;
	unsigned seed = 0;
	double alpha = 1.0;
	double beta = 0.0;
	bool timings_required = false;
	bool refine_chain = false;
	int refine_steps = 10;
	int refine_passes = 1;
	float refine_lr_scale = 1.f;
	const char* refine_on = "q0"; // q0|q1|q2
	double q1_eps = 0.005;
	double q2_eps = 0.030;
	double q1_depth_slack_mult = 1.0;
	double q1_normal_slack_mult = 1.0;

	for (int i = 1; i < argc; ++i)
	{
		if (strcmp(argv[i], "--obj") == 0 && i + 1 < argc)
			obj_specs.push_back(argv[++i]);
		else if (strcmp(argv[i], "--method") == 0 && i + 1 < argc)
			method_arg = argv[++i];
		else if (strcmp(argv[i], "--phase") == 0 && i + 1 < argc)
			phase = argv[++i];
		else if (strcmp(argv[i], "--floors-json") == 0 && i + 1 < argc)
			floors_path = argv[++i];
		else if (strcmp(argv[i], "--out-json") == 0 && i + 1 < argc)
			out_json = argv[++i];
		else if (strcmp(argv[i], "--max-candidates") == 0 && i + 1 < argc)
			max_candidates = atoi(argv[++i]);
		else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc)
		{
			seed = (unsigned)strtoul(argv[++i], NULL, 10);
			seed_set = true;
		}
		else if (strcmp(argv[i], "--knobs-json") == 0 && i + 1 < argc)
			knobs_json_path = argv[++i];
		else if (strcmp(argv[i], "--export-cut-dir") == 0 && i + 1 < argc)
			export_cut_dir = argv[++i];
		else if (strcmp(argv[i], "--timings-json") == 0 && i + 1 < argc)
			timings_path = argv[++i];
		else if (strcmp(argv[i], "--alpha") == 0 && i + 1 < argc)
			alpha = strtod(argv[++i], NULL);
		else if (strcmp(argv[i], "--beta") == 0 && i + 1 < argc)
			beta = strtod(argv[++i], NULL);
		else if (strcmp(argv[i], "--timings-required") == 0)
			timings_required = true;
		else if (strcmp(argv[i], "--refine-chain") == 0)
			refine_chain = true;
		else if (strcmp(argv[i], "--refine-steps") == 0 && i + 1 < argc)
			refine_steps = atoi(argv[++i]);
		else if (strcmp(argv[i], "--refine-passes") == 0 && i + 1 < argc)
			refine_passes = atoi(argv[++i]);
		else if (strcmp(argv[i], "--refine-lr-scale") == 0 && i + 1 < argc)
			refine_lr_scale = float(strtod(argv[++i], NULL));
		else if (strcmp(argv[i], "--refine-on") == 0 && i + 1 < argc)
			refine_on = argv[++i];
		else if (strcmp(argv[i], "--q1-eps") == 0 && i + 1 < argc)
			q1_eps = strtod(argv[++i], NULL);
		else if (strcmp(argv[i], "--q2-eps") == 0 && i + 1 < argc)
			q2_eps = strtod(argv[++i], NULL);
		else if (strcmp(argv[i], "--q1-depth-slack-mult") == 0 && i + 1 < argc)
			q1_depth_slack_mult = strtod(argv[++i], NULL);
		else if (strcmp(argv[i], "--q1-normal-slack-mult") == 0 && i + 1 < argc)
			q1_normal_slack_mult = strtod(argv[++i], NULL);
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

	if (obj_specs.empty() || !floors_path || !out_json)
	{
		usage();
		return 1;
	}
	if (!isPhaseAB(phase) && !isPhaseStructural(phase))
	{
		fprintf(stderr, "invalid --phase %s (want A|B|AB|C|D|G|CD|CDG|CB|R|F)\n", phase);
		return 1;
	}
	if (!(q1_depth_slack_mult > 0.0) || !(q1_normal_slack_mult > 0.0))
	{
		fprintf(stderr, "--q1-depth-slack-mult / --q1-normal-slack-mult must be > 0\n");
		return 1;
	}
	if (strcmp(method_arg, "stock") != 0 && strcmp(method_arg, "diffsimp") != 0 && strcmp(method_arg, "both") != 0)
	{
		fprintf(stderr, "invalid --method %s (want stock|diffsimp|both)\n", method_arg);
		return 1;
	}
	if (max_candidates < 0)
	{
		fprintf(stderr, "--max-candidates must be >= 0 (0 = unlimited)\n");
		return 1;
	}
	if (refine_steps < 0)
	{
		fprintf(stderr, "--refine-steps must be >= 0\n");
		return 1;
	}
	if (timings_required && !timings_path)
	{
		fprintf(stderr, "--timings-required set but --timings-json was not given\n");
		return 1;
	}

	std::vector<std::string> methods;
	if (strcmp(method_arg, "stock") == 0 || strcmp(method_arg, "both") == 0)
		methods.push_back("stock");
	if (strcmp(method_arg, "diffsimp") == 0 || strcmp(method_arg, "both") == 0)
		methods.push_back("diffsimp");

	Floors floors;
	std::string floors_err;
	if (!loadFloors(floors_path, floors, floors_err))
	{
		fprintf(stderr, "%s\n", floors_err.c_str());
		return 1;
	}

	std::map<std::string, IngestedTiming> timings;
	bool timings_present = false;
	if (timings_path)
	{
		std::string timings_err;
		if (!loadTimingsPath(timings_path, timings, timings_err))
		{
			fprintf(stderr, "%s\n", timings_err.c_str());
			return 1;
		}
		timings_present = !timings.empty();
		if (!timings_present)
		{
			if (timings_required)
			{
				fprintf(stderr, "timings-required: no usable frame timings in %s\n", timings_path);
				return 1;
			}
			fprintf(stderr, "warning: no usable frame timings in %s; ranking stays proxy-only\n", timings_path);
		}
		else
			fprintf(stderr, "ingested %zu timing record(s) from %s\n", timings.size(), timings_path);
	}

	std::vector<std::string> obj_paths;
	for (const std::string& spec : obj_specs)
		splitPaths(spec.c_str(), obj_paths);

	std::vector<MeshData> meshes;
	for (const std::string& path : obj_paths)
	{
		MeshData mesh;
		mesh.path = path;
		mesh.name = meshStem(path);
		if (!loadObj(path.c_str(), mesh.positions, mesh.indices))
			return 1;
		meshes.push_back(std::move(mesh));
	}
	if (meshes.empty())
	{
		fprintf(stderr, "no meshes loaded\n");
		return 1;
	}

	std::vector<SearchKnobs> configs;
	if (knobs_json_path)
	{
		std::string knobs_err;
		std::vector<SearchKnobs> loaded;
		if (!loadKnobsJson(knobs_json_path, loaded, knobs_err))
		{
			fprintf(stderr, "%s\n", knobs_err.c_str());
			return 1;
		}
		SearchKnobs def = defaultKnobs();
		configs.push_back(def);
		for (const SearchKnobs& k : loaded)
		{
			if (knobsEqual(k, def))
				continue;
			configs.push_back(k);
			if (max_candidates > 0 && int(configs.size()) >= max_candidates)
				break;
		}
		fprintf(stderr, "hierarchy search: loaded %zu knob config(s) from %s (phase %s ignored for grid)\n",
		    configs.size(), knobs_json_path, phase);
	}
	else
		configs = generateCandidates(phase, max_candidates, seed_set, seed);
	fprintf(stderr, "hierarchy search: %zu config(s), %zu method(s), %zu mesh(es), phase %s\n",
	    configs.size(), methods.size(), meshes.size(), phase);

	std::vector<CandidateResult> candidates;
	std::vector<CurastExportResult> exports;
	int next_id = 0;
	std::map<std::string, QualityGateStuckStats> default_stuck;
	const SearchKnobs default_knobs = defaultKnobs();

	for (const SearchKnobs& knobs : configs)
	{
		clodConfig cfg = knobsToConfig(knobs);
		for (const std::string& method : methods)
		{
			CandidateResult cand = {};
			cand.id = next_id++;
			cand.knobs = knobs;
			cand.method = method;
			cand.accepted = true;
			cand.gates.dagOk = true;
			cand.gates.seamsUnmoved = true;
			cand.gates.stuck_rate = true;
			cand.gates.appearance = true;
			cand.gates.hausdorff = true;

			bool use_diffsimp = method == "diffsimp";
			double cut_sum = 0;
			int cut_n = 0;

			for (const MeshData& mesh : meshes)
			{
				EvalBake bake = runBakeConfig(mesh.positions, mesh.indices, cfg, use_diffsimp);
				MeshResult mr = {};
				mr.name = mesh.name;

				std::vector<QualityGateGroupView> gate_groups;
				std::vector<std::vector<QualityGateClusterView>> gate_clusters;
				fillBakeGateViews(bake, gate_groups, gate_clusters);
				std::string gate_reason;
				if (!qualityGateDagOk(gate_groups.empty() ? NULL : gate_groups.data(), gate_groups.size(), &gate_reason))
				{
					cand.gates.dagOk = false;
					rejectCandidate(cand, gate_reason);
				}
				if (use_diffsimp)
				{
					if (!qualityGateSeamsUnmoved(gate_groups.empty() ? NULL : gate_groups.data(), gate_groups.size(),
					        bake.vertex_count, bake.snapshots, mesh.positions.data(), &gate_reason))
					{
						cand.gates.seamsUnmoved = false;
						rejectCandidate(cand, gate_reason);
					}
				}

				QualityGateStuckStats stuck = bakeStuckStats(bake);
				mr.stuck_groups = stuck.stuck_groups;
				mr.nonroot_groups = stuck.nonroot_groups;
				mr.stuck_rate = stuck.stuck_rate;
				const std::string stuck_key = mesh.name + "/" + method;
				if (knobsEqual(knobs, default_knobs))
					default_stuck[stuck_key] = stuck;
				else
				{
					auto it = default_stuck.find(stuck_key);
					if (it != default_stuck.end() && qualityGateStuckRejects(stuck, it->second, &gate_reason))
					{
						cand.gates.stuck_rate = false;
						rejectCandidate(cand, gate_reason);
					}
				}

				Vec3 center;
				float radius;
				meshBounds(mesh.positions, center, radius);
				std::vector<Vec3> dirs;
				buildIcosahedronDirs(dirs);
				float fovy = kFovyDeg * (float)M_PI / 180.f;
				float proj = 1.f / tanf(fovy * 0.5f);
				float znear = 0.01f * radius;
				float camDist = 2.5f * radius;
				Vec3 eye0 = add(center, scale(dirs[0], camDist));

				int mid_depth = bakeMaxDepth(bake) / 2;

				for (int ti = 0; ti < kThresholdCount; ++ti)
				{
					int thr = kThresholds[ti];
					float t = pixelThreshold(thr);
					double view_iou[12] = {};
					Metrics m = evalBakeAgainstRef(mesh.positions, mesh.indices, bake, t, thr == 2 ? view_iou : NULL);
					mr.thr[ti].m = m;
					mr.thr[ti].has_view_iou = (thr == 2);
					if (thr == 2)
					{
						for (int v = 0; v < kViews; ++v)
							mr.thr[ti].view_iou[v] = view_iou[v];
						cut_sum += double(m.cut_tris);
						cut_n++;
						mr.thr[ti].has_hausdorff = true;
						mr.thr[ti].hausdorff = depthCutHausdorff(bake, mesh.positions, mesh.indices, mid_depth);
					}

					FloorMetrics floor = lookupFloor(floors, mesh.name, method, thr);
					if (floor.present)
					{
						mr.thr[ti].has_deltas = true;
						mr.thr[ti].d_iou = floor.iou - m.iou;
						mr.thr[ti].d_depth = m.depth_mae - floor.depth_mae;
						mr.thr[ti].d_normal = m.normal_deg - floor.normal_deg;
					}
					if (!floor.present)
					{
						cand.gates.appearance = false;
						char buf[256];
						snprintf(buf, sizeof(buf), "appearance: missing floor for %s/%s/thr=%d", mesh.name.c_str(), method.c_str(), thr);
						rejectCandidate(cand, buf);
					}
					else if (!qualityGateIouOk(m.iou, floor.iou))
					{
						cand.gates.appearance = false;
						char buf[256];
						snprintf(buf, sizeof(buf), "iou: %s/%s/thr=%d iou %.6f < floor %.6f - 1e-4",
						    mesh.name.c_str(), method.c_str(), thr, m.iou, floor.iou);
						rejectCandidate(cand, buf);
					}
					else if (!qualityGateDepthMaeOk(m.depth_mae, floor.depth_mae))
					{
						cand.gates.appearance = false;
						char buf[256];
						snprintf(buf, sizeof(buf), "depth_mae: %s/%s/thr=%d depth_mae %.8f > floor %.8f + 1e-5",
						    mesh.name.c_str(), method.c_str(), thr, m.depth_mae, floor.depth_mae);
						rejectCandidate(cand, buf);
					}
					else if (!qualityGateNormalDegOk(m.normal_deg, floor.normal_deg))
					{
						cand.gates.appearance = false;
						char buf[256];
						snprintf(buf, sizeof(buf), "normal_deg: %s/%s/thr=%d normal_deg %.6f > floor %.6f + 1e-3",
						    mesh.name.c_str(), method.c_str(), thr, m.normal_deg, floor.normal_deg);
						rejectCandidate(cand, buf);
					}

					if (thr == 2 && floor.present && floor.has_hausdorff && mr.thr[ti].has_hausdorff)
					{
						if (!qualityGateHausdorffOk(double(mr.thr[ti].hausdorff), floor.hausdorff))
						{
							cand.gates.hausdorff = false;
							char buf[256];
							snprintf(buf, sizeof(buf), "hausdorff: %s/%s/thr=2 %.6f > floor %.6f + slack",
							    mesh.name.c_str(), method.c_str(), mr.thr[ti].hausdorff, floor.hausdorff);
							rejectCandidate(cand, buf);
						}
					}

					if (export_cut_dir)
					{
						using clock = std::chrono::steady_clock;
						auto t0 = clock::now();
						CutGeom cut = assembleCutWithSnapshots(bake, mesh.positions, eye0.x, eye0.y, eye0.z, proj, znear, t);
						PackedCut packed = packCut(cut);
						double assemble_ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
						CurastCutDump dump = {};
						dump.mesh = mesh.name.c_str();
						dump.method = method.c_str();
						dump.config_id = cand.id;
						dump.thr_px = thr;
						dump.camera.eye[0] = eye0.x;
						dump.camera.eye[1] = eye0.y;
						dump.camera.eye[2] = eye0.z;
						dump.camera.lookat[0] = center.x;
						dump.camera.lookat[1] = center.y;
						dump.camera.lookat[2] = center.z;
						dump.camera.fovy_deg = kFovyDeg;
						dump.camera.znear = znear;
						dump.camera.proj_px = proj;
						dump.camera.resolution[0] = 1920;
						dump.camera.resolution[1] = 1080;
						dump.positions = packed.positions.empty() ? NULL : packed.positions.data();
						dump.vertex_count = packed.positions.size() / 3;
						dump.indices = packed.indices.empty() ? NULL : packed.indices.data();
						dump.index_count = packed.indices.size();
						dump.has_cut_assemble_ms = true;
						dump.cut_assemble_ms = float(assemble_ms);
						// Empty cuts still write metadata with zero-length buffers.
						static const float kDummyPos[3] = {0, 0, 0};
						static const unsigned int kDummyIdx[3] = {0, 0, 0};
						if (!dump.positions)
						{
							dump.positions = kDummyPos;
							dump.vertex_count = 0;
						}
						if (!dump.indices)
						{
							dump.indices = kDummyIdx;
							dump.index_count = 0;
						}
						CurastExportResult er;
						if (exportCutForCurast(export_cut_dir, dump, &er))
							exports.push_back(er);
						else
							fprintf(stderr, "warning: failed to export cut %s %s cfg%d thr%d\n",
							    mesh.name.c_str(), method.c_str(), cand.id, thr);
					}
				}
				cand.meshes.push_back(std::move(mr));
			}

			cand.score_mean_cut_tris_thr2 = cut_n ? cut_sum / double(cut_n) : 0.0;
			applyTimingsToCandidate(cand, meshes, timings, alpha, beta, timings_present);
			classifyQualityTracks(cand, floors, q1_eps, q2_eps, q1_depth_slack_mult, q1_normal_slack_mult);
			fprintf(stderr, "  candidate %d method=%s accepted=%s track=%s d_iou=%.5f score_thr2=%.1f coverage=%s%s%s\n",
			    cand.id, cand.method.c_str(), cand.accepted ? "true" : "false", cand.quality.track.c_str(),
			    cand.quality.max_d_iou, cand.score_mean_cut_tris_thr2, cand.timing_coverage.c_str(),
			    cand.reject_reason.empty() ? "" : " reason=", cand.reject_reason.c_str());
			candidates.push_back(std::move(cand));
		}
	}

	if (export_cut_dir && !curastWriteManifest(export_cut_dir, exports))
		fprintf(stderr, "warning: failed to write cut manifest under %s\n", export_cut_dir);

	int best_proxy_id = -1;
	double best_proxy_score = 0;
	int best_joint_id = -1;
	double best_joint_score = 0;
	int best_q1_id = -1;
	double best_q1_score = 0;
	int best_q2_id = -1;
	double best_q2_score = 0;
	for (const CandidateResult& c : candidates)
	{
		if (c.accepted)
		{
			if (best_proxy_id < 0 || c.score_mean_cut_tris_thr2 < best_proxy_score ||
			    (c.score_mean_cut_tris_thr2 == best_proxy_score && c.id < best_proxy_id))
			{
				best_proxy_id = c.id;
				best_proxy_score = c.score_mean_cut_tris_thr2;
			}
			if (c.timing_coverage == "full" && c.has_score_joint)
			{
				if (best_joint_id < 0 || c.score_joint < best_joint_score ||
				    (c.score_joint == best_joint_score && c.id < best_joint_id))
				{
					best_joint_id = c.id;
					best_joint_score = c.score_joint;
				}
			}
		}
		if (c.quality.hard_valid && c.quality.q1)
		{
			if (best_q1_id < 0 || c.score_mean_cut_tris_thr2 < best_q1_score ||
			    (c.score_mean_cut_tris_thr2 == best_q1_score && c.id < best_q1_id))
			{
				best_q1_id = c.id;
				best_q1_score = c.score_mean_cut_tris_thr2;
			}
		}
		if (c.quality.hard_valid && c.quality.q2)
		{
			if (best_q2_id < 0 || c.score_mean_cut_tris_thr2 < best_q2_score ||
			    (c.score_mean_cut_tris_thr2 == best_q2_score && c.id < best_q2_id))
			{
				best_q2_id = c.id;
				best_q2_score = c.score_mean_cut_tris_thr2;
			}
		}
	}

	int best_id = best_joint_id >= 0 ? best_joint_id : best_proxy_id;
	double best_score = best_joint_id >= 0 ? best_joint_score : best_proxy_score;

	RefineChainJson refine = {};
	refine.enabled = refine_chain;
	refine.steps = refine_steps;
	refine.passes = refine_passes;
	refine.lr_scale = refine_lr_scale;
	refine.applied = false;
	refine.has_gates_ok = false;
	refine.gates_ok = false;
	if (refine_chain)
	{
		int refine_target_id = best_id;
		if (strcmp(refine_on, "q1") == 0)
			refine_target_id = best_q1_id;
		else if (strcmp(refine_on, "q2") == 0)
			refine_target_id = best_q2_id;
		else if (strcmp(refine_on, "q0") != 0)
		{
			fprintf(stderr, "invalid --refine-on %s (want q0|q1|q2)\n", refine_on);
			return 1;
		}

		const CandidateResult* winner = NULL;
		for (const CandidateResult& c : candidates)
			if (c.id == refine_target_id)
				winner = &c;
		if (!winner || refine_target_id < 0)
			refine.skip_reason = std::string("no ") + refine_on + " candidate to refine";
		else if (winner->method != "diffsimp")
			refine.skip_reason = "winner method is not diffsimp; refine-chain needs DiffSimp histories";
		else if (refine_steps <= 0)
			refine.skip_reason = "refine-steps <= 0";
		else if (refine_passes <= 0)
			refine.skip_reason = "refine-passes <= 0";
		else if (!(refine_lr_scale > 0.f))
			refine.skip_reason = "refine-lr-scale must be > 0";
		else
		{
			fprintf(stderr, "refine-chain: refine-on=%s target id=%d track=%s steps=%d passes=%d lr_scale=%.3f\n",
			    refine_on, refine_target_id, winner->quality.track.c_str(), refine_steps, refine_passes, refine_lr_scale);
			double L_sum_before = 0, L_sum_after = 0;
			int L_n = 0;
			double metric_sum_before[3][4] = {};
			double metric_sum_after[3][4] = {};
			int metric_n = 0;
			bool any = false;
			refine.has_gates_ok = true;
			refine.gates_ok = true;
			const int total_steps = refine_steps * refine_passes;
			for (size_t mi = 0; mi < meshes.size(); ++mi)
			{
				if (mi >= winner->meshes.size())
					break;
				float Lb = 0, La = 0;
				Metrics after[3] = {};
				fprintf(stderr, "refine-chain: mesh %s winner id=%d total_steps=%d (steps=%d x passes=%d) lr_scale=%.3f\n",
				    meshes[mi].name.c_str(), winner->id, total_steps, refine_steps, refine_passes, refine_lr_scale);
				if (!refineChainOnBake(meshes[mi], winner->knobs, total_steps, refine_lr_scale, Lb, La, after))
					continue;
				any = true;
				L_sum_before += Lb;
				L_sum_after += La;
				L_n++;
				for (int ti = 0; ti < kThresholdCount; ++ti)
				{
					const Metrics& b = winner->meshes[mi].thr[ti].m;
					metric_sum_before[ti][0] += b.iou;
					metric_sum_before[ti][1] += b.depth_mae;
					metric_sum_before[ti][2] += b.normal_deg;
					metric_sum_before[ti][3] += double(b.cut_tris);
					metric_sum_after[ti][0] += after[ti].iou;
					metric_sum_after[ti][1] += after[ti].depth_mae;
					metric_sum_after[ti][2] += after[ti].normal_deg;
					metric_sum_after[ti][3] += double(after[ti].cut_tris);

					int thr = kThresholds[ti];
					FloorMetrics floor = lookupFloor(floors, meshes[mi].name, winner->method, thr);
					if (!floor.present)
					{
						refine.gates_ok = false;
						if (refine.gates_fail_reason.empty())
						{
							char buf[256];
							snprintf(buf, sizeof(buf), "missing floor for %s/%s/thr=%d after refine",
							    meshes[mi].name.c_str(), winner->method.c_str(), thr);
							refine.gates_fail_reason = buf;
						}
					}
					else if (!qualityGateIouOk(after[ti].iou, floor.iou) ||
					         !qualityGateDepthMaeOk(after[ti].depth_mae, floor.depth_mae) ||
					         !qualityGateNormalDegOk(after[ti].normal_deg, floor.normal_deg))
					{
						refine.gates_ok = false;
						if (refine.gates_fail_reason.empty())
						{
							char buf[320];
							snprintf(buf, sizeof(buf),
							    "%s/%s/thr=%d post-refine gate fail iou=%.6f depth=%.8f normal=%.6f",
							    meshes[mi].name.c_str(), winner->method.c_str(), thr,
							    after[ti].iou, after[ti].depth_mae, after[ti].normal_deg);
							refine.gates_fail_reason = buf;
						}
					}
				}
				metric_n++;
			}
			if (!any)
				refine.skip_reason = "refine-chain failed on all meshes";
			else
			{
				refine.applied = true;
				if (L_n)
				{
					refine.has_loss = true;
					refine.L_before = float(L_sum_before / double(L_n));
					refine.L_after = float(L_sum_after / double(L_n));
				}
				if (metric_n)
				{
					refine.has_metrics = true;
					for (int ti = 0; ti < kThresholdCount; ++ti)
					{
						refine.metrics_before[ti].iou = metric_sum_before[ti][0] / double(metric_n);
						refine.metrics_before[ti].depth_mae = metric_sum_before[ti][1] / double(metric_n);
						refine.metrics_before[ti].normal_deg = metric_sum_before[ti][2] / double(metric_n);
						refine.metrics_before[ti].cut_tris = size_t(llround(metric_sum_before[ti][3] / double(metric_n)));
						refine.metrics_after[ti].iou = metric_sum_after[ti][0] / double(metric_n);
						refine.metrics_after[ti].depth_mae = metric_sum_after[ti][1] / double(metric_n);
						refine.metrics_after[ti].normal_deg = metric_sum_after[ti][2] / double(metric_n);
						refine.metrics_after[ti].cut_tris = size_t(llround(metric_sum_after[ti][3] / double(metric_n)));
					}
					refine.cut_tris_thr2_before = refine.metrics_before[1].cut_tris;
					refine.cut_tris_thr2_after = refine.metrics_after[1].cut_tris;
				}
			}
		}
		if (!refine.applied)
			fprintf(stderr, "refine-chain skipped: %s\n", refine.skip_reason.c_str());
	}

	FILE* out = fopen(out_json, "wb");
	if (!out)
	{
		fprintf(stderr, "failed to write %s\n", out_json);
		return 1;
	}

	std::string git = tryGitSha();
	fprintf(out, "{\n");
	fprintf(out, "  \"schema\": \"clusterlod_hierarchy_search/v2\",\n");
	fprintf(out, "  \"evaluator_version\": \"clod_autoresearch_qtracks_v2\",\n");
	if (git.empty())
		fprintf(out, "  \"git\": null,\n");
	else
		fprintf(out, "  \"git\": \"%s\",\n", git.c_str());
	fprintf(out, "  \"phase\": \"%s\",\n", phase);
	fprintf(out, "  \"floors_path\": \"%s\",\n", jsonEscape(floors_path).c_str());
	fprintf(out, "  \"search_method\": \"nested_cartesian_grid\",\n");
	fprintf(out, "  \"max_candidates\": %d,\n", max_candidates);
	fprintf(out, "  \"quality_policy\": {\n");
	fprintf(out, "    \"q0\": \"strict floors unchanged; accepted flag\",\n");
	fprintf(out, "    \"q1_eps\": %.6g,\n", q1_eps);
	fprintf(out, "    \"q2_eps\": %.6g,\n", q2_eps);
	fprintf(out, "    \"q1_depth_slack_mult\": %.6g,\n", q1_depth_slack_mult);
	fprintf(out, "    \"q1_normal_slack_mult\": %.6g,\n", q1_normal_slack_mult);
	fprintf(out, "    \"q1_depth_base_slack\": %.6g,\n", kQualityGateDepthSlack);
	fprintf(out, "    \"q1_normal_base_slack\": %.6g,\n", kQualityGateNormalSlack);
	fprintf(out, "    \"q1_tail_p95_mult\": 2.0,\n");
	fprintf(out, "    \"q1_tail_worst_mult\": 4.0,\n");
	fprintf(out, "    \"q2_tail_p95\": 0.06,\n");
	fprintf(out, "    \"q2_tail_worst\": 0.12,\n");
	fprintf(out, "    \"note\": \"Q1/Q2 never replace Q0; depth/normal mults are floor-relative discovery axes (cand<=floor*m+slack)\"\n");
	fprintf(out, "  },\n");
	fprintf(out, "  \"candidates\": [\n");

	for (size_t ci = 0; ci < candidates.size(); ++ci)
	{
		const CandidateResult& c = candidates[ci];
		const SearchKnobs& k = c.knobs;
		clodConfig cfg = knobsToConfig(k);
		fprintf(out, "    {\n");
		fprintf(out, "      \"id\": %d,\n", c.id);
		fprintf(out, "      \"config\": {\n");
		fprintf(out, "        \"partition_size\": %zu,\n", k.partition_size);
		fprintf(out, "        \"partition_spatial\": %s,\n", k.partition_spatial ? "true" : "false");
		fprintf(out, "        \"partition_sort\": %s,\n", k.partition_sort ? "true" : "false");
		fprintf(out, "        \"partition_repair_passes\": %d,\n", k.partition_repair_passes);
		fprintf(out, "        \"max_triangles\": %zu,\n", k.max_triangles);
		fprintf(out, "        \"max_vertices\": %zu,\n", cfg.max_vertices);
		fprintf(out, "        \"min_triangles\": %zu,\n", cfg.min_triangles);
		fprintf(out, "        \"cluster_spatial\": %s,\n", k.cluster_spatial ? "true" : "false");
		fprintf(out, "        \"cluster_fill_weight\": %.6g,\n", k.cluster_fill_weight);
		fprintf(out, "        \"cluster_split_factor\": %.6g,\n", k.cluster_split_factor);
		fprintf(out, "        \"simplify_ratio\": %.6g,\n", k.simplify_ratio);
		fprintf(out, "        \"simplify_threshold\": %.6g,\n", k.simplify_threshold);
		fprintf(out, "        \"simplify_error_merge_previous\": %.6g,\n", k.simplify_error_merge_previous);
		fprintf(out, "        \"simplify_error_merge_additive\": %.6g\n", k.simplify_error_merge_additive);
		fprintf(out, "      },\n");
		fprintf(out, "      \"method\": \"%s\",\n", c.method.c_str());
		fprintf(out, "      \"accepted\": %s,\n", c.accepted ? "true" : "false");
		if (c.reject_reason.empty())
			fprintf(out, "      \"reject_reason\": null,\n");
		else
			fprintf(out, "      \"reject_reason\": \"%s\",\n", jsonEscape(c.reject_reason).c_str());
		fprintf(out, "      \"gates\": {\n");
		fprintf(out, "        \"dagOk\": %s,\n", c.gates.dagOk ? "true" : "false");
		fprintf(out, "        \"seamsUnmoved\": %s,\n", c.gates.seamsUnmoved ? "true" : "false");
		fprintf(out, "        \"stuck_rate\": %s,\n", c.gates.stuck_rate ? "true" : "false");
		fprintf(out, "        \"appearance\": %s,\n", c.gates.appearance ? "true" : "false");
		fprintf(out, "        \"hausdorff\": %s\n", c.gates.hausdorff ? "true" : "false");
		fprintf(out, "      },\n");
		fprintf(out, "      \"quality_track\": \"%s\",\n", c.quality.track.c_str());
		fprintf(out, "      \"quality\": {\n");
		fprintf(out, "        \"track\": \"%s\",\n", c.quality.track.c_str());
		fprintf(out, "        \"hard_valid\": %s,\n", c.quality.hard_valid ? "true" : "false");
		fprintf(out, "        \"q0\": %s,\n", c.quality.q0 ? "true" : "false");
		fprintf(out, "        \"q1\": %s,\n", c.quality.q1 ? "true" : "false");
		fprintf(out, "        \"q2\": %s,\n", c.quality.q2 ? "true" : "false");
		fprintf(out, "        \"max_d_iou\": %.8f,\n", c.quality.max_d_iou);
		fprintf(out, "        \"max_view_d_iou\": %.8f,\n", c.quality.max_view_d_iou);
		fprintf(out, "        \"p95_view_d_iou\": %.8f,\n", c.quality.p95_view_d_iou);
		fprintf(out, "        \"q1_depth_slack_mult\": %.6g,\n", c.quality.q1_depth_slack_mult);
		fprintf(out, "        \"q1_normal_slack_mult\": %.6g,\n", c.quality.q1_normal_slack_mult);
		fprintf(out, "        \"max_depth_slack_mult_needed\": %.6g,\n", c.quality.max_depth_slack_mult_needed);
		fprintf(out, "        \"max_normal_slack_mult_needed\": %.6g,\n", c.quality.max_normal_slack_mult_needed);
		fprintf(out, "        \"q1_at_1x\": %s,\n", c.quality.q1_at_1x ? "true" : "false");
		fprintf(out, "        \"q1_at_2x\": %s,\n", c.quality.q1_at_2x ? "true" : "false");
		fprintf(out, "        \"q1_at_4x\": %s,\n", c.quality.q1_at_4x ? "true" : "false");
		fprintf(out, "        \"note\": \"%s\"\n", jsonEscape(c.quality.note).c_str());
		fprintf(out, "      },\n");
		fprintf(out, "      \"score_mean_cut_tris_thr2\": %.4f,\n", c.score_mean_cut_tris_thr2);
		if (c.has_score_joint)
			fprintf(out, "      \"score_joint\": %.6g,\n", c.score_joint);
		else
			fprintf(out, "      \"score_joint\": null,\n");
		fprintf(out, "      \"frame_time\": {\n");
		if (c.has_cut_ms)
			fprintf(out, "        \"cut_ms\": %.6g,\n", c.mean_cut_ms);
		else
			fprintf(out, "        \"cut_ms\": null,\n");
		if (c.has_curast_ms)
			fprintf(out, "        \"curast_ms\": %.6g,\n", c.mean_curast_ms);
		else
			fprintf(out, "        \"curast_ms\": null,\n");
		if (c.has_total_ms)
			fprintf(out, "        \"total_ms\": %.6g,\n", c.mean_total_ms);
		else
			fprintf(out, "        \"total_ms\": null,\n");
		fprintf(out, "        \"coverage\": \"%s\"\n", c.timing_coverage.empty() ? "none" : c.timing_coverage.c_str());
		fprintf(out, "      },\n");
		fprintf(out, "      \"meshes\": {\n");
		for (size_t mi = 0; mi < c.meshes.size(); ++mi)
		{
			const MeshResult& mr = c.meshes[mi];
			fprintf(out, "        \"%s\": {\n", jsonEscape(mr.name).c_str());
			fprintf(out, "          \"stuck_groups\": %d,\n", mr.stuck_groups);
			fprintf(out, "          \"nonroot_groups\": %d,\n", mr.nonroot_groups);
			fprintf(out, "          \"stuck_rate\": %.6f,\n", mr.stuck_rate);
			fprintf(out, "          \"thr\": {\n");
			for (int ti = 0; ti < kThresholdCount; ++ti)
			{
				const Metrics& m = mr.thr[ti].m;
				fprintf(out, "            \"%d\": {\"iou\": %.6f, \"depth_mae\": %.8f, \"normal_deg\": %.6f, \"cut_tris\": %zu",
				    kThresholds[ti], m.iou, m.depth_mae, m.normal_deg, m.cut_tris);
				if (mr.thr[ti].has_hausdorff)
					fprintf(out, ", \"hausdorff\": %.6f", mr.thr[ti].hausdorff);
				else
					fprintf(out, ", \"hausdorff\": null");
				if (mr.thr[ti].has_deltas)
					fprintf(out, ", \"d_iou\": %.8f, \"d_depth\": %.8f, \"d_normal\": %.8f",
					    mr.thr[ti].d_iou, mr.thr[ti].d_depth, mr.thr[ti].d_normal);
				else
					fprintf(out, ", \"d_iou\": null, \"d_depth\": null, \"d_normal\": null");
				if (mr.thr[ti].has_view_iou)
				{
					fprintf(out, ", \"view_iou\": [");
					for (int v = 0; v < kViews; ++v)
						fprintf(out, "%s%.6f", v ? ", " : "", mr.thr[ti].view_iou[v]);
					fprintf(out, "]");
				}
				fprintf(out, "}%s\n", (ti + 1 < kThresholdCount) ? "," : "");
			}
			fprintf(out, "          }\n");
			fprintf(out, "        }%s\n", (mi + 1 < c.meshes.size()) ? "," : "");
		}
		fprintf(out, "      }\n");
		fprintf(out, "    }%s\n", (ci + 1 < candidates.size()) ? "," : "");
	}

	fprintf(out, "  ],\n");
	double best_cut_tris = 0;
	double best_joint_value = 0;
	bool best_has_joint = false;
	for (const CandidateResult& c : candidates)
	{
		if (c.id != best_id)
			continue;
		best_cut_tris = c.score_mean_cut_tris_thr2;
		best_has_joint = c.has_score_joint;
		best_joint_value = c.score_joint;
	}
	if (best_id < 0)
		fprintf(out, "  \"best\": null,\n");
	else if (best_joint_id >= 0)
		fprintf(out, "  \"best\": { \"id\": %d, \"by\": \"joint\", \"score_mean_cut_tris_thr2\": %.4f, \"score_joint\": %.6g },\n",
		    best_id, best_cut_tris, best_score);
	else if (best_has_joint)
		fprintf(out, "  \"best\": { \"id\": %d, \"by\": \"proxy\", \"score_mean_cut_tris_thr2\": %.4f, \"score_joint\": %.6g },\n",
		    best_id, best_cut_tris, best_joint_value);
	else
		fprintf(out, "  \"best\": { \"id\": %d, \"by\": \"proxy\", \"score_mean_cut_tris_thr2\": %.4f, \"score_joint\": null },\n",
		    best_id, best_cut_tris);

	if (best_proxy_id < 0)
		fprintf(out, "  \"best_proxy\": null,\n");
	else
		fprintf(out, "  \"best_proxy\": { \"id\": %d, \"score_mean_cut_tris_thr2\": %.4f },\n", best_proxy_id, best_proxy_score);

	if (best_joint_id < 0)
		fprintf(out, "  \"best_joint\": null,\n");
	else
		fprintf(out, "  \"best_joint\": { \"id\": %d, \"score_joint\": %.6g },\n", best_joint_id, best_joint_score);

	if (best_q1_id < 0)
		fprintf(out, "  \"best_q1\": null,\n");
	else
		fprintf(out, "  \"best_q1\": { \"id\": %d, \"score_mean_cut_tris_thr2\": %.4f, \"note\": \"discovery; not a strict winner\" },\n",
		    best_q1_id, best_q1_score);
	if (best_q2_id < 0)
		fprintf(out, "  \"best_q2\": null,\n");
	else
		fprintf(out, "  \"best_q2\": { \"id\": %d, \"score_mean_cut_tris_thr2\": %.4f, \"note\": \"broad research; not a strict winner\" },\n",
		    best_q2_id, best_q2_score);

	fprintf(out, "  \"refine_chain\": {\n");
	fprintf(out, "    \"enabled\": %s,\n", refine.enabled ? "true" : "false");
	fprintf(out, "    \"steps\": %d,\n", refine.steps);
	fprintf(out, "    \"passes\": %d,\n", refine.passes);
	fprintf(out, "    \"lr_scale\": %.4f,\n", refine.lr_scale);
	fprintf(out, "    \"applied\": %s,\n", refine.applied ? "true" : "false");
	if (refine.skip_reason.empty())
		fprintf(out, "    \"skip_reason\": null,\n");
	else
		fprintf(out, "    \"skip_reason\": \"%s\",\n", jsonEscape(refine.skip_reason).c_str());
	if (refine.has_loss)
	{
		fprintf(out, "    \"L_before\": %.8f,\n", refine.L_before);
		fprintf(out, "    \"L_after\": %.8f,\n", refine.L_after);
	}
	else
	{
		fprintf(out, "    \"L_before\": null,\n");
		fprintf(out, "    \"L_after\": null,\n");
	}
	if (refine.has_metrics)
	{
		auto writeMetrics = [&](const char* key, const Metrics* m) {
			fprintf(out, "    \"%s\": {\n", key);
			fprintf(out, "      \"thr\": {\n");
			for (int ti = 0; ti < kThresholdCount; ++ti)
				fprintf(out, "        \"%d\": {\"iou\": %.6f, \"depth_mae\": %.8f, \"normal_deg\": %.6f, \"cut_tris\": %zu}%s\n",
				    kThresholds[ti], m[ti].iou, m[ti].depth_mae, m[ti].normal_deg, m[ti].cut_tris,
				    (ti + 1 < kThresholdCount) ? "," : "");
			fprintf(out, "      }\n");
			fprintf(out, "    },\n");
		};
		writeMetrics("metrics_before", refine.metrics_before);
		writeMetrics("metrics_after", refine.metrics_after);
		fprintf(out, "    \"cut_tris_thr2_before\": %zu,\n", refine.cut_tris_thr2_before);
		fprintf(out, "    \"cut_tris_thr2_after\": %zu,\n", refine.cut_tris_thr2_after);
	}
	else
	{
		fprintf(out, "    \"metrics_before\": null,\n");
		fprintf(out, "    \"metrics_after\": null,\n");
		fprintf(out, "    \"cut_tris_thr2_before\": null,\n");
		fprintf(out, "    \"cut_tris_thr2_after\": null,\n");
	}
	if (refine.has_gates_ok)
		fprintf(out, "    \"gates_ok\": %s,\n", refine.gates_ok ? "true" : "false");
	else
		fprintf(out, "    \"gates_ok\": null,\n");
	if (refine.gates_fail_reason.empty())
		fprintf(out, "    \"gates_fail_reason\": null\n");
	else
		fprintf(out, "    \"gates_fail_reason\": \"%s\"\n", jsonEscape(refine.gates_fail_reason).c_str());
	fprintf(out, "  },\n");

	const char* hook_status = "stub";
	if (timings_present)
		hook_status = "export+ingest";
	else if (export_cut_dir)
		hook_status = "export";
	fprintf(out, "  \"curast_hook\": {\n");
	fprintf(out, "    \"status\": \"%s\",\n", hook_status);
	fprintf(out, "    \"export_schema\": \"clusterlod_cut_export/v1\",\n");
	fprintf(out, "    \"timing_schema\": \"%s\",\n", kCurastFrameTimingSchema);
	fprintf(out, "    \"batch_schema\": \"%s\",\n", kCurastTimingsBatchSchema);
	if (timings_path)
		fprintf(out, "    \"timings_path\": \"%s\",\n", jsonEscape(timings_path).c_str());
	else
		fprintf(out, "    \"timings_path\": null,\n");
	fprintf(out, "    \"alpha\": %.6g,\n", timings_present ? alpha : 0.0);
	fprintf(out, "    \"beta\": %.6g,\n", timings_present ? beta : 0.0);
	fprintf(out, "    \"note\": \"full_frame_time = cut_assemble_ms + curast_visbuffer_pipeline_ms\"\n");
	fprintf(out, "  }\n");
	fprintf(out, "}\n");
	fclose(out);

	fprintf(stderr, "wrote %s (%zu candidates, best id=%d proxy=%d joint=%d q1=%d q2=%d)\n",
	    out_json, candidates.size(), best_id, best_proxy_id, best_joint_id, best_q1_id, best_q2_id);
	return 0;
}
