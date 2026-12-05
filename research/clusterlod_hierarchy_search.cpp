// Discrete clodConfig search over Phase A+B knobs with soft-raster quality gates.
// Research-only; built behind MESHOPT_BUILD_DIFFSIMP.
//
// Search method: nested cartesian grid truncated by --max-candidates.
// Candidate id 0 is always clodDefaultConfig(128). Optional --seed shuffles the rest.

#define CLUSTERLOD_IMPLEMENTATION
#include "meshoptimizer.h"
#include "clusterlod.h"
#include "clusterlod_diffsimp.h"
#include "clusterlod_curast_hook.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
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

static const double kIouSlack = 1e-4;
static const double kDepthSlack = 1e-5;
static const double kNormalSlack = 1e-3;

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

static Metrics evalBakeAgainstRef(const std::vector<float>& original, const std::vector<unsigned int>& indices, const EvalBake& bake, float threshold)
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
	}

	Metrics out = {};
	out.iou = iouSum / double(kViews);
	out.depth_mae = depthSum / double(kViews);
	out.normal_deg = normalSum / double(kViews);
	out.cut_tris = cut_tris;
	return out;
}

static EvalBake runBakeConfig(const std::vector<float>& positions, const std::vector<unsigned int>& indices, clodConfig config, bool use_diffsimp)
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
	size_t max_triangles;
	bool cluster_spatial;
	float cluster_fill_weight;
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
	k.max_triangles = c.max_triangles;
	k.cluster_spatial = c.cluster_spatial;
	k.cluster_fill_weight = c.cluster_fill_weight;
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
	c.cluster_spatial = k.cluster_spatial;
	c.cluster_fill_weight = k.cluster_fill_weight;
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
	       a.max_triangles == b.max_triangles && a.cluster_spatial == b.cluster_spatial &&
	       feq(a.cluster_fill_weight, b.cluster_fill_weight) && feq(a.simplify_ratio, b.simplify_ratio) &&
	       feq(a.simplify_threshold, b.simplify_threshold) &&
	       feq(a.simplify_error_merge_previous, b.simplify_error_merge_previous) &&
	       feq(a.simplify_error_merge_additive, b.simplify_error_merge_additive);
}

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

	SearchKnobs def = defaultKnobs();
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

	std::vector<SearchKnobs> grid;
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
			for (const auto& thr_kv : method_kv.second.obj)
			{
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
};

struct MeshResult
{
	std::string name;
	ThrMetrics thr[3];
};

struct CandidateResult
{
	int id;
	SearchKnobs knobs;
	std::string method;
	bool accepted;
	std::string reject_reason;
	double score_mean_cut_tris_thr2;
	std::vector<MeshResult> meshes;
};

static void usage()
{
	fprintf(stderr,
	    "usage: clusterlod_hierarchy_search --obj path[,path...] [--obj path] --method stock|diffsimp|both\n"
	    "       --phase A|B|AB --floors-json path --out-json path [--max-candidates N] [--seed N]\n"
	    "       [--export-cut-dir path]\n"
	    "\n"
	    "Search method: nested cartesian grid truncated by --max-candidates.\n"
	    "Candidate id 0 is always clodDefaultConfig(128). Optional --seed shuffles the remaining grid.\n"
	    "\n"
	    "Phase A (outer to inner): partition_size {8,16,24}, partition_spatial {true,false},\n"
	    "  max_triangles {64,128} (max_vertices=max_triangles, min_triangles=max_triangles/3),\n"
	    "  cluster_spatial {false,true}, cluster_fill_weight {0.0,0.5} when spatial.\n"
	    "Phase B: simplify_ratio {0.4,0.5,0.6}, simplify_threshold {0.85},\n"
	    "  simplify_error_merge_previous {1.0,1.25}, simplify_error_merge_additive {0.0,0.1}.\n"
	    "AB = A x B (A outer). Default --method both, --phase AB.\n"
	    "\n"
	    "Gates vs --floors-json (clusterlod_baseline_floors/v1), slack so identity survives float noise:\n"
	    "  iou >= floor.iou - 1e-4, depth_mae <= floor.depth_mae + 1e-5, normal_deg <= floor.normal_deg + 1e-3\n"
	    "Reject candidate if any gate fails on any requested mesh/thr. Score: mean cut_tris at thr=2.\n");
}

int main(int argc, char** argv)
{
	std::vector<std::string> obj_specs;
	const char* method_arg = "both";
	const char* phase = "AB";
	const char* floors_path = NULL;
	const char* out_json = NULL;
	const char* export_cut_dir = NULL;
	int max_candidates = 0;
	bool seed_set = false;
	unsigned seed = 0;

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
		else if (strcmp(argv[i], "--export-cut-dir") == 0 && i + 1 < argc)
			export_cut_dir = argv[++i];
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
	if (strcmp(phase, "A") != 0 && strcmp(phase, "B") != 0 && strcmp(phase, "AB") != 0)
	{
		fprintf(stderr, "invalid --phase %s (want A|B|AB)\n", phase);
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

	std::vector<SearchKnobs> configs = generateCandidates(phase, max_candidates, seed_set, seed);
	fprintf(stderr, "hierarchy search: %zu config(s), %zu method(s), %zu mesh(es), phase %s\n",
	    configs.size(), methods.size(), meshes.size(), phase);

	std::vector<CandidateResult> candidates;
	std::vector<CurastExportResult> exports;
	int next_id = 0;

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

			bool use_diffsimp = method == "diffsimp";
			double cut_sum = 0;
			int cut_n = 0;

			for (const MeshData& mesh : meshes)
			{
				EvalBake bake = runBakeConfig(mesh.positions, mesh.indices, cfg, use_diffsimp);
				MeshResult mr;
				mr.name = mesh.name;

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

				for (int ti = 0; ti < kThresholdCount; ++ti)
				{
					int thr = kThresholds[ti];
					float t = pixelThreshold(thr);
					Metrics m = evalBakeAgainstRef(mesh.positions, mesh.indices, bake, t);
					mr.thr[ti].m = m;

					if (thr == 2)
					{
						cut_sum += double(m.cut_tris);
						cut_n++;
					}

					FloorMetrics floor = lookupFloor(floors, mesh.name, method, thr);
					if (!floor.present)
					{
						if (cand.accepted)
						{
							cand.accepted = false;
							char buf[256];
							snprintf(buf, sizeof(buf), "missing floor for %s/%s/thr=%d", mesh.name.c_str(), method.c_str(), thr);
							cand.reject_reason = buf;
						}
					}
					else if (m.iou < floor.iou - kIouSlack)
					{
						if (cand.accepted)
						{
							cand.accepted = false;
							char buf[256];
							snprintf(buf, sizeof(buf), "%s/%s/thr=%d iou %.6f < floor %.6f - 1e-4",
							    mesh.name.c_str(), method.c_str(), thr, m.iou, floor.iou);
							cand.reject_reason = buf;
						}
					}
					else if (m.depth_mae > floor.depth_mae + kDepthSlack)
					{
						if (cand.accepted)
						{
							cand.accepted = false;
							char buf[256];
							snprintf(buf, sizeof(buf), "%s/%s/thr=%d depth_mae %.8f > floor %.8f + 1e-5",
							    mesh.name.c_str(), method.c_str(), thr, m.depth_mae, floor.depth_mae);
							cand.reject_reason = buf;
						}
					}
					else if (m.normal_deg > floor.normal_deg + kNormalSlack)
					{
						if (cand.accepted)
						{
							cand.accepted = false;
							char buf[256];
							snprintf(buf, sizeof(buf), "%s/%s/thr=%d normal_deg %.6f > floor %.6f + 1e-3",
							    mesh.name.c_str(), method.c_str(), thr, m.normal_deg, floor.normal_deg);
							cand.reject_reason = buf;
						}
					}

					if (export_cut_dir)
					{
						CutGeom cut = assembleCutWithSnapshots(bake, mesh.positions, eye0.x, eye0.y, eye0.z, proj, znear, t);
						PackedCut packed = packCut(cut);
						CurastCutDump dump = {};
						dump.mesh = mesh.name.c_str();
						dump.method = method.c_str();
						dump.config_id = cand.id;
						dump.thr_px = thr;
						dump.camera.eye[0] = eye0.x;
						dump.camera.eye[1] = eye0.y;
						dump.camera.eye[2] = eye0.z;
						dump.camera.fovy_deg = kFovyDeg;
						dump.camera.znear = znear;
						dump.camera.proj_px = proj;
						dump.camera.resolution[0] = 1920;
						dump.camera.resolution[1] = 1080;
						dump.positions = packed.positions.empty() ? NULL : packed.positions.data();
						dump.vertex_count = packed.positions.size() / 3;
						dump.indices = packed.indices.empty() ? NULL : packed.indices.data();
						dump.index_count = packed.indices.size();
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
			fprintf(stderr, "  candidate %d method=%s accepted=%s score_thr2=%.1f%s%s\n",
			    cand.id, cand.method.c_str(), cand.accepted ? "true" : "false", cand.score_mean_cut_tris_thr2,
			    cand.reject_reason.empty() ? "" : " reason=", cand.reject_reason.c_str());
			candidates.push_back(std::move(cand));
		}
	}

	if (export_cut_dir && !curastWriteManifest(export_cut_dir, exports))
		fprintf(stderr, "warning: failed to write cut manifest under %s\n", export_cut_dir);

	int best_id = -1;
	double best_score = 0;
	for (const CandidateResult& c : candidates)
	{
		if (!c.accepted)
			continue;
		if (best_id < 0 || c.score_mean_cut_tris_thr2 < best_score ||
		    (c.score_mean_cut_tris_thr2 == best_score && c.id < best_id))
		{
			best_id = c.id;
			best_score = c.score_mean_cut_tris_thr2;
		}
	}

	FILE* out = fopen(out_json, "wb");
	if (!out)
	{
		fprintf(stderr, "failed to write %s\n", out_json);
		return 1;
	}

	std::string git = tryGitSha();
	fprintf(out, "{\n");
	fprintf(out, "  \"schema\": \"clusterlod_hierarchy_search/v1\",\n");
	if (git.empty())
		fprintf(out, "  \"git\": null,\n");
	else
		fprintf(out, "  \"git\": \"%s\",\n", git.c_str());
	fprintf(out, "  \"phase\": \"%s\",\n", phase);
	fprintf(out, "  \"floors_path\": \"%s\",\n", jsonEscape(floors_path).c_str());
	fprintf(out, "  \"search_method\": \"nested_cartesian_grid\",\n");
	fprintf(out, "  \"max_candidates\": %d,\n", max_candidates);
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
		fprintf(out, "        \"max_triangles\": %zu,\n", k.max_triangles);
		fprintf(out, "        \"max_vertices\": %zu,\n", cfg.max_vertices);
		fprintf(out, "        \"min_triangles\": %zu,\n", cfg.min_triangles);
		fprintf(out, "        \"cluster_spatial\": %s,\n", k.cluster_spatial ? "true" : "false");
		fprintf(out, "        \"cluster_fill_weight\": %.6g,\n", k.cluster_fill_weight);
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
		fprintf(out, "      \"score_mean_cut_tris_thr2\": %.4f,\n", c.score_mean_cut_tris_thr2);
		fprintf(out, "      \"meshes\": {\n");
		for (size_t mi = 0; mi < c.meshes.size(); ++mi)
		{
			const MeshResult& mr = c.meshes[mi];
			fprintf(out, "        \"%s\": {\n", jsonEscape(mr.name).c_str());
			fprintf(out, "          \"thr\": {\n");
			for (int ti = 0; ti < kThresholdCount; ++ti)
			{
				const Metrics& m = mr.thr[ti].m;
				fprintf(out, "            \"%d\": {\"iou\": %.6f, \"depth_mae\": %.8f, \"normal_deg\": %.6f, \"cut_tris\": %zu}%s\n",
				    kThresholds[ti], m.iou, m.depth_mae, m.normal_deg, m.cut_tris,
				    (ti + 1 < kThresholdCount) ? "," : "");
			}
			fprintf(out, "          }\n");
			fprintf(out, "        }%s\n", (mi + 1 < c.meshes.size()) ? "," : "");
		}
		fprintf(out, "      }\n");
		fprintf(out, "    }%s\n", (ci + 1 < candidates.size()) ? "," : "");
	}

	fprintf(out, "  ],\n");
	if (best_id < 0)
		fprintf(out, "  \"best\": null,\n");
	else
		fprintf(out, "  \"best\": { \"id\": %d, \"score_mean_cut_tris_thr2\": %.4f },\n", best_id, best_score);
	fprintf(out, "  \"curast_hook\": {\n");
	fprintf(out, "    \"status\": \"stub\",\n");
	fprintf(out, "    \"export_schema\": \"clusterlod_cut_export/v1\",\n");
	fprintf(out, "    \"note\": \"full_frame_time = cut_assemble_ms + curast_visbuffer_pipeline_ms\"\n");
	fprintf(out, "  }\n");
	fprintf(out, "}\n");
	fclose(out);

	fprintf(stderr, "wrote %s (%zu candidates, best id=%d)\n", out_json, candidates.size(), best_id);
	return 0;
}
