// Multi-view silhouette / depth / normal evaluation for clusterlod CLOD cuts.
// Depth at triangle pixels uses affine interpolation in screen space (not 1/z).

#define CLUSTERLOD_IMPLEMENTATION
#include "meshoptimizer.h"
#include "clusterlod.h"
#include "clusterlod_chain.h"
#include "clusterlod_diffsimp.h"
#include "clusterlod_loss.h"
#include "diffsimp/src/history_internal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <utility>
#include <vector>

static const int kW = 256;
static const int kH = 256;
static const int kViews = 12;
static const float kFovyDeg = 45.f;
static const float kViewportH = 1080.f;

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
	int snapshot; // index into snapshots, or -1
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
	std::vector<float> normal; // xyz per pixel, world space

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
	float sx, sy, sz; // pixel coords (center 0.5..), view-space depth for z-buffer
};

static float edgeFn(float ax, float ay, float bx, float by, float cx, float cy)
{
	return (cx - ax) * (by - ay) - (cy - ay) * (bx - ax);
}

// Top-left fill rule: include top/left shared edges (D3D-style for CCW screen winding).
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

static Metrics compareSelf(const Frame& ref)
{
	Metrics m = compareFrames(ref, ref);
	m.cut_tris = 0;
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

// Per-group snapshot positions for cut rasterization: indices refer to original vertex ids.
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

static EvalBake runBake(const std::vector<float>& positions, const std::vector<unsigned int>& indices, int mode, std::vector<diffsimp_History*>* histories = NULL)
{
	clodMesh mesh = {};
	mesh.indices = indices.data();
	mesh.index_count = indices.size();
	mesh.vertex_count = positions.size() / 3;
	mesh.vertex_positions = positions.data();
	mesh.vertex_positions_stride = sizeof(float) * 3;

	clodConfig config = clodDefaultConfig(128);
	clodDiffsimpContext diff_ctx = {};
	diff_ctx.group_histories = histories;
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

	EvalBake bake = {};
	bake.vertex_count = mesh.vertex_count;
	clodBuild(config, mesh, &bake, recordBake);
	return bake;
}

static void subdivideIcosphere(std::vector<Vec3>& verts, std::vector<unsigned int>& tris, int levels)
{
	for (int level = 0; level < levels; ++level)
	{
		std::map<unsigned long long, unsigned int> midpoint_cache;
		auto midpoint = [&](unsigned int a, unsigned int b) -> unsigned int {
			unsigned int lo = a < b ? a : b;
			unsigned int hi = a < b ? b : a;
			unsigned long long key = (static_cast<unsigned long long>(lo) << 32) | hi;
			auto it = midpoint_cache.find(key);
			if (it != midpoint_cache.end())
				return it->second;
			Vec3 va = verts[a];
			Vec3 vb = verts[b];
			Vec3 mid = norm(scale(add(va, vb), 0.5f));
			unsigned int idx = (unsigned int)verts.size();
			verts.push_back(mid);
			midpoint_cache[key] = idx;
			return idx;
		};

		std::vector<unsigned int> next;
		next.reserve(tris.size() * 4);
		for (size_t i = 0; i + 2 < tris.size(); i += 3)
		{
			unsigned int i0 = tris[i];
			unsigned int i1 = tris[i + 1];
			unsigned int i2 = tris[i + 2];
			unsigned int m01 = midpoint(i0, i1);
			unsigned int m12 = midpoint(i1, i2);
			unsigned int m20 = midpoint(i2, i0);
			unsigned int quad[4][3] = {
			    {i0, m01, m20},
			    {i1, m12, m01},
			    {i2, m20, m12},
			    {m01, m12, m20},
			};
			for (int q = 0; q < 4; ++q)
			{
				next.push_back(quad[q][0]);
				next.push_back(quad[q][1]);
				next.push_back(quad[q][2]);
			}
		}
		tris.swap(next);
	}
}

static void buildBumpySphere(std::vector<float>& positions, std::vector<unsigned int>& indices, int subdiv)
{
	std::vector<Vec3> verts;
	std::vector<unsigned int> tris;
	buildIcosahedronDirs(verts);

	unsigned int icofaces[20][3] = {
	    {0, 2, 8}, {0, 10, 2}, {0, 4, 6}, {0, 8, 4}, {0, 6, 10},
	    {1, 9, 3}, {1, 3, 11}, {1, 6, 4}, {1, 4, 9}, {1, 11, 6},
	    {2, 7, 5}, {2, 5, 8}, {2, 10, 7}, {3, 5, 7}, {3, 9, 5},
	    {3, 7, 11}, {4, 8, 9}, {5, 9, 8}, {6, 11, 10}, {7, 10, 11},
	};
	for (int f = 0; f < 20; ++f)
	{
		tris.push_back(icofaces[f][0]);
		tris.push_back(icofaces[f][1]);
		tris.push_back(icofaces[f][2]);
	}

	subdivideIcosphere(verts, tris, subdiv);

	float amp = 0.12f;
	for (auto& v : verts)
	{
		float theta = acosf(fmaxf(-1.f, fminf(1.f, v.y)));
		float phi = atan2f(v.z, v.x);
		float y22 = sinf(theta) * sinf(theta) * sinf(2.f * phi);
		float r = 1.f + amp * y22;
		v = scale(v, r);
	}

	positions.resize(verts.size() * 3);
	for (size_t i = 0; i < verts.size(); ++i)
	{
		positions[i * 3 + 0] = verts[i].x;
		positions[i * 3 + 1] = verts[i].y;
		positions[i * 3 + 2] = verts[i].z;
	}
	indices = tris;
}

static float pixelThreshold(int pixels)
{
	// Same scale as demo/nanite.cpp (2 px at 1080p -> 2e-3).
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

static float relL2(const float* analytic, const float* numeric, int n)
{
	double num = 0.0;
	double den = 0.0;
	for (int i = 0; i < n; ++i)
	{
		double d = double(analytic[i]) - double(numeric[i]);
		num += d * d;
		den += double(numeric[i]) * double(numeric[i]);
	}
	if (den < 1e-20)
		return (num < 1e-16) ? 0.f : 1e10f;
	return float(sqrt(num / den));
}

static bool finiteDifferenceLoss(const float* cut0, const float* ref, const unsigned int* idx, const ClodLossRay& ray, const float* grad, const char* label)
{
	const float eps = 1e-4f;
	float numeric[9];
	float cut[9];
	memcpy(cut, cut0, sizeof(cut));
	for (int k = 0; k < 9; ++k)
	{
		cut[k] = cut0[k] + eps;
		float lp = clodAppearanceLossRays(cut, 3, idx, 3, ref, idx, 3, &ray, 1, NULL);
		cut[k] = cut0[k] - eps;
		float lm = clodAppearanceLossRays(cut, 3, idx, 3, ref, idx, 3, &ray, 1, NULL);
		cut[k] = cut0[k];
		numeric[k] = (lp - lm) / (2.f * eps);
	}
	float rel = relL2(grad, numeric, 9);
	if (!(rel < 5e-3f))
	{
		fprintf(stderr, "self-test: %s finite-difference relL2 %.6g\n", label, rel);
		fprintf(stderr, "  analytic");
		for (int k = 0; k < 9; ++k)
			fprintf(stderr, " %.6g", grad[k]);
		fprintf(stderr, "\n  numeric ");
		for (int k = 0; k < 9; ++k)
			fprintf(stderr, " %.6g", numeric[k]);
		fprintf(stderr, "\n");
		return false;
	}
	return true;
}

// One triangle in z=0, one camera on +Z, one central ray that hits the interior.
// Loss reduces to |z_cut - z_ref|. Moving the three vertices by (0,0,eps)
// changes z_cut by eps, so dL/dz_i = alpha, beta, gamma respectively.
// Check analytic vs that closed form, then vs finite differences (relL2 < 5e-3).
static bool runLossSelfTest()
{
	const unsigned int idx[3] = {0, 1, 2};
	// Reference triangle in the plane z=0. Cut is the same triangle shifted to z=0.25,
	// so the central ray (vertical, through an interior point) has |z_cut - z_ref| = 0.25.
	const float ref[9] = {
	    0.f, 0.f, 0.f,
	    1.f, 0.f, 0.f,
	    0.f, 1.f, 0.f,
	};
	const float cut[9] = {
	    0.f, 0.f, 0.25f,
	    1.f, 0.f, 0.25f,
	    0.f, 1.f, 0.25f,
	};
	// Barycentrics of (0.25, 0.25) on (0,0), (1,0), (0,1).
	const float alpha = 0.5f;
	const float beta = 0.25f;
	const float gamma = 0.25f;

	ClodLossRay ray = {};
	ray.origin[0] = 0.25f;
	ray.origin[1] = 0.25f;
	ray.origin[2] = 5.f;
	ray.direction[0] = 0.f;
	ray.direction[1] = 0.f;
	ray.direction[2] = -1.f;
	// Camera on +Z looking toward -Z: z_cam = world_z - eye_z.
	ray.view_z[0] = 0.f;
	ray.view_z[1] = 0.f;
	ray.view_z[2] = 1.f;
	ray.view_z[3] = -5.f;
	ray.plane_point[2] = 0.f;
	ray.plane_normal[2] = 1.f;

	float grad[9];
	float loss = clodAppearanceLossRays(cut, 3, idx, 3, ref, idx, 3, &ray, 1, grad);
	if (fabsf(loss - 0.25f) > 1e-5f)
	{
		fprintf(stderr, "self-test: loss reduced to |z_cut-z_ref| got %.8f want 0.25\n", loss);
		return false;
	}
	if (fabsf(grad[2] - alpha) > 1e-4f || fabsf(grad[5] - beta) > 1e-4f || fabsf(grad[8] - gamma) > 1e-4f)
	{
		fprintf(stderr, "self-test: dL/dz want (alpha,beta,gamma)=(%.4f,%.4f,%.4f) got (%.6f,%.6f,%.6f)\n",
		    alpha, beta, gamma, grad[2], grad[5], grad[8]);
		return false;
	}
	for (int k = 0; k < 9; ++k)
	{
		if (k == 2 || k == 5 || k == 8)
			continue;
		if (fabsf(grad[k]) > 1e-4f)
		{
			fprintf(stderr, "self-test: expected zero lateral gradient at flat triangle, component %d = %.6g\n", k, grad[k]);
			return false;
		}
	}
	if (!finiteDifferenceLoss(cut, ref, idx, ray, grad, "flat-depth"))
		return false;

	// Tilted cut: barycentrics depend on lateral vertex motion, so dL/dx and dL/dy are nonzero.
	const float tilted[9] = {
	    0.f, 0.f, 0.20f,
	    1.f, 0.f, 0.50f,
	    0.f, 1.f, 0.30f,
	};
	float grad_tilt[9];
	clodAppearanceLossRays(tilted, 3, idx, 3, ref, idx, 3, &ray, 1, grad_tilt);
	if (!finiteDifferenceLoss(tilted, ref, idx, ray, grad_tilt, "tilted-depth"))
		return false;

	// Cut covers the ray, reference does not: miss penalty plus silhouette pull.
	const float ref_miss[9] = {
	    10.f, 10.f, 0.f,
	    11.f, 10.f, 0.f,
	    10.f, 11.f, 0.f,
	};
	float grad_sil[9];
	float loss_sil = clodAppearanceLossRays(cut, 3, idx, 3, ref_miss, idx, 3, &ray, 1, grad_sil);
	const float sil = 0.1f * 0.25f * 0.25f;
	if (fabsf(loss_sil - (1.f + sil)) > 1e-5f)
	{
		fprintf(stderr, "self-test: silhouette loss got %.8f want %.8f\n", loss_sil, 1.f + sil);
		return false;
	}
	if (!finiteDifferenceLoss(cut, ref_miss, idx, ray, grad_sil, "silhouette"))
		return false;

	return true;
}

static bool runSelfTest()
{
	std::vector<float> positions = {0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f};
	std::vector<unsigned int> indices = {0, 1, 2};

	Vec3 center = {0.333f, 0.333f, 0.f};
	float radius = 1.f;
	Vec3 eye = {0.f, 0.f, 5.f};

	Frame ref;
	rasterizeMesh(positions, indices, eye, center, radius, ref);

	size_t covered = 0;
	for (unsigned char c : ref.cover)
		covered += c;

	if (covered == 0)
	{
		fprintf(stderr, "self-test: triangle produced empty coverage\n");
		return false;
	}

	Metrics m = compareSelf(ref);
	if (fabs(m.iou - 1.0) > 1e-6 || m.depth_mae > 1e-6f || m.normal_deg > 1e-6f)
	{
		fprintf(stderr, "self-test: expected IoU=1 depth=0 normal=0 got iou=%.6f depth=%.6f normal=%.6f\n", m.iou, m.depth_mae, m.normal_deg);
		return false;
	}
	if (!runLossSelfTest())
		return false;

	// Verify buildBumpySphere(..., 2) produces a welded watertight manifold (V=162, F=320, 0 boundary edges).
	{
		std::vector<float> sp;
		std::vector<unsigned int> si;
		buildBumpySphere(sp, si, 2);
		if (sp.size() != 162 * 3 || si.size() != 320 * 3)
		{
			fprintf(stderr, "self-test: expected sphere V=162 F=320 got V=%zu F=%zu\n", sp.size() / 3, si.size() / 3);
			return false;
		}
		std::map<std::pair<unsigned int, unsigned int>, int> edge_counts;
		for (size_t t = 0; t + 2 < si.size(); t += 3)
		{
			unsigned int tri[3] = {si[t], si[t + 1], si[t + 2]};
			for (int e = 0; e < 3; ++e)
			{
				unsigned int a = tri[e];
				unsigned int b = tri[(e + 1) % 3];
				if (a > b)
					std::swap(a, b);
				edge_counts[std::make_pair(a, b)]++;
			}
		}
		for (const auto& kv : edge_counts)
		{
			if (kv.second != 2)
			{
				fprintf(stderr, "self-test: non-manifold or boundary edge (%u,%u) count=%d on sphere\n",
				    kv.first.first, kv.first.second, kv.second);
				return false;
			}
		}
	}

	return true;
}

static void printTableRow(const char* mesh, const char* method, int thr, const Metrics& m)
{
	printf("%-8s %-8s %-4d %-7.4f %-10.5f %-11.4f %zu\n", mesh, method, thr, m.iou, m.depth_mae, m.normal_deg, m.cut_tris);
}

static int evalMesh(const char* meshName, std::vector<float>& positions, std::vector<unsigned int>& indices)
{
	const char* methods[] = {"stock", "diffsimp", "snap"};
	const int mode[] = {0, 1, 2};
	int thresholds[] = {1, 2, 4};

	printf("%-8s %-8s %-4s %-7s %-10s %-11s %s\n", "mesh", "method", "thr", "iou", "depth_mae", "normal_deg", "cut_tris");

	for (int mi = 0; mi < 3; ++mi)
	{
		EvalBake bake = runBake(positions, indices, mode[mi]);
		for (int thr : thresholds)
		{
			float t = pixelThreshold(thr);
			Metrics m = evalBakeAgainstRef(positions, indices, bake, t);
			printTableRow(meshName, methods[mi], thr, m);
		}
	}
	return 0;
}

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

// Two-sided distance between this group's rendered surface and the finer surface
// it approximates (the input mesh for leaves, otherwise the child groups).
static float groupHausdorff(const EvalBake& bake, int g, const std::vector<float>& original)
{
	const EvalGroup& group = bake.groups[size_t(g)];
	if (group.snapshot < 0)
		return 0.f;

	std::vector<float> packed;
	std::vector<unsigned int> src, dst;
	std::vector<int> local(bake.vertex_count, -1);
	std::vector<char> used(bake.groups.size(), 0);
	bool any_root = false;
	for (size_t ci = 0; ci < group.clusters.size(); ++ci)
	{
		const EvalCluster& cluster = group.clusters[ci];
		if (cluster.refined < 0)
			any_root = true;
		else if (cluster.refined < int(bake.groups.size()))
			used[size_t(cluster.refined)] = 1;
	}

	if (any_root)
	{
		local.assign(bake.vertex_count, -1);
		for (size_t ci = 0; ci < group.clusters.size(); ++ci)
			if (group.clusters[ci].refined < 0)
				appendCluster(original.data(), bake.vertex_count, group.clusters[ci].indices, local, packed, src);
	}
	for (size_t cg = 0; cg < bake.groups.size(); ++cg)
	{
		if (!used[cg] || bake.groups[cg].snapshot < 0)
			continue;
		local.assign(bake.vertex_count, -1);
		const std::vector<float>& child_pos = bake.snapshots[size_t(bake.groups[cg].snapshot)];
		for (size_t ci = 0; ci < bake.groups[cg].clusters.size(); ++ci)
			appendCluster(child_pos.data(), bake.vertex_count, bake.groups[cg].clusters[ci].indices, local, packed, src);
	}

	local.assign(bake.vertex_count, -1);
	const std::vector<float>& self_pos = bake.snapshots[size_t(group.snapshot)];
	for (size_t ci = 0; ci < group.clusters.size(); ++ci)
		appendCluster(self_pos.data(), bake.vertex_count, group.clusters[ci].indices, local, packed, dst);

	if (src.empty() || dst.empty())
		return 0.f;

	clodMesh mesh = {};
	mesh.vertex_positions = packed.data();
	mesh.vertex_count = packed.size() / 3;
	mesh.vertex_positions_stride = sizeof(float) * 3;
	return clodSimplifyError(&mesh, src.data(), src.size(), dst.data(), dst.size());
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

static void updateDagErrors(EvalBake& bake, const std::vector<float>& original, std::vector<char>& dirty, float merge_prev, float merge_add)
{
	for (size_t g = 0; g < bake.groups.size(); ++g)
	{
		for (size_t ci = 0; ci < bake.groups[g].clusters.size(); ++ci)
		{
			int refined = bake.groups[g].clusters[ci].refined;
			if (refined >= 0 && dirty[size_t(refined)])
				dirty[g] = 1;
		}
	}

	for (size_t g = 0; g < bake.groups.size(); ++g)
	{
		EvalGroup& group = bake.groups[g];
		float children = 0.f;
		for (size_t ci = 0; ci < group.clusters.size(); ++ci)
		{
			int refined = group.clusters[ci].refined;
			if (refined >= 0)
				children = std::max(children, bake.groups[size_t(refined)].simplified.error);
		}
		if (!(group.simplified.error < 1e20f))
			continue;
		if (dirty[g])
		{
			float h = groupHausdorff(bake, int(g), original);
			group.simplified.error = std::max(children * merge_prev, h) + h * merge_add;
		}
		else if (children * merge_prev > group.simplified.error)
			group.simplified.error = children * merge_prev;
	}
}

struct LossVert
{
	int group;
	unsigned int canonical;
	unsigned char locked;
};

struct LossCut
{
	std::vector<float> positions;
	std::vector<unsigned int> indices;
	std::vector<LossVert> verts;
};

static int refineMesh(const char* meshName, std::vector<float>& positions, std::vector<unsigned int>& indices, int steps)
{
	if (steps < 0)
		steps = 0;

	Vec3 center;
	float radius;
	meshBounds(positions, center, radius);

	const int loss_res = 64;
	float fovy = kFovyDeg * (float)M_PI / 180.f;
	float proj = 1.f / tanf(fovy * 0.5f);
	float znear = 0.01f * radius;
	float cam_dist = 2.5f * radius;
	float threshold = pixelThreshold(2);

	EvalBake stock = runBake(positions, indices, 0);
	EvalBake forward = runBake(positions, indices, 1);
	EvalBake refined = forward;

	// Cut from the +Z bounding-sphere camera at thr=2. Connectivity stays frozen.
	float cx = center.x;
	float cy = center.y;
	float cz = center.z + cam_dist;
	std::vector<std::pair<int, int>> cut;
	for (size_t g = 0; g < refined.groups.size(); ++g)
	{
		const EvalGroup& group = refined.groups[g];
		for (size_t c = 0; c < group.clusters.size(); ++c)
		{
			const EvalCluster& cluster = group.clusters[c];
			bool refined_ok = cluster.refined < 0 || boundsError(refined.groups[size_t(cluster.refined)].simplified, cx, cy, cz, proj, znear) <= threshold;
			bool group_over = boundsError(group.simplified, cx, cy, cz, proj, znear) > threshold;
			if (refined_ok && group_over)
				cut.push_back(std::make_pair(int(g), int(c)));
		}
	}

	std::vector<std::vector<char>> in_cut(refined.groups.size());
	for (size_t g = 0; g < refined.groups.size(); ++g)
		in_cut[g].assign(refined.groups[g].clusters.size(), 0);
	for (size_t i = 0; i < cut.size(); ++i)
		in_cut[size_t(cut[i].first)][size_t(cut[i].second)] = 1;

	// Position-welded locks: boundary and cut/non-cut seams stay fixed, including
	// any index duplicates that share a position (e.g. UV/normal seams in OBJ meshes).
	std::vector<std::vector<unsigned int>> remaps(refined.groups.size());
	LossCut loss_cut;
	for (size_t g = 0; g < refined.groups.size(); ++g)
	{
		bool any = false;
		for (size_t c = 0; c < in_cut[g].size(); ++c)
			any = any || in_cut[g][c];
		if (!any || refined.groups[g].snapshot < 0)
			continue;

		const std::vector<float>& snap = refined.snapshots[size_t(refined.groups[g].snapshot)];
		remaps[g].resize(refined.vertex_count);
		meshopt_generatePositionRemap(remaps[g].data(), snap.data(), refined.vertex_count, sizeof(float) * 3);
		const unsigned int* remap = remaps[g].data();

		std::vector<char> used_cut(refined.vertex_count, 0);
		std::vector<char> used_other(refined.vertex_count, 0);
		std::map<unsigned long long, int> edges;
		for (size_t c = 0; c < refined.groups[g].clusters.size(); ++c)
		{
			const std::vector<unsigned int>& idx = refined.groups[g].clusters[c].indices;
			char* used = in_cut[g][c] ? used_cut.data() : used_other.data();
			for (size_t i = 0; i < idx.size(); ++i)
				if (idx[i] < refined.vertex_count)
					used[remap[idx[i]]] = 1;
			for (size_t i = 0; i + 2 < idx.size(); i += 3)
			{
				unsigned int v[3] = {idx[i], idx[i + 1], idx[i + 2]};
				for (int e = 0; e < 3; ++e)
				{
					unsigned int a = remap[v[e]];
					unsigned int b = remap[v[(e + 1) % 3]];
					if (a == b)
						continue;
					if (a > b)
						std::swap(a, b);
					unsigned long long key = (unsigned long long)a << 32 | b;
					edges[key] += 1;
				}
			}
		}
		std::vector<unsigned char> weld_lock(refined.vertex_count, 0);
		for (std::map<unsigned long long, int>::const_iterator it = edges.begin(); it != edges.end(); ++it)
		{
			if (it->second != 1)
				continue;
			weld_lock[unsigned(it->first >> 32)] = 1;
			weld_lock[unsigned(it->first & 0xffffffffu)] = 1;
		}
		for (size_t v = 0; v < refined.vertex_count; ++v)
			if (used_other[v])
				weld_lock[v] = 1;

		std::vector<int> local(refined.vertex_count, -1);
		for (size_t c = 0; c < refined.groups[g].clusters.size(); ++c)
		{
			if (!in_cut[g][c])
				continue;
			const std::vector<unsigned int>& idx = refined.groups[g].clusters[c].indices;
			for (size_t i = 0; i + 2 < idx.size(); i += 3)
			{
				unsigned int tri[3];
				bool ok = true;
				for (int k = 0; k < 3; ++k)
				{
					unsigned int v = idx[i + k];
					if (v >= refined.vertex_count)
					{
						ok = false;
						break;
					}
					unsigned int r = remap[v];
					if (local[r] < 0)
					{
						local[r] = int(loss_cut.verts.size());
						LossVert lv;
						lv.group = int(g);
						lv.canonical = r;
						lv.locked = weld_lock[r] || !used_cut[r];
						loss_cut.verts.push_back(lv);
						loss_cut.positions.push_back(snap[r * 3 + 0]);
						loss_cut.positions.push_back(snap[r * 3 + 1]);
						loss_cut.positions.push_back(snap[r * 3 + 2]);
					}
					tri[k] = unsigned(local[r]);
				}
				if (!ok)
					continue;
				loss_cut.indices.push_back(tri[0]);
				loss_cut.indices.push_back(tri[1]);
				loss_cut.indices.push_back(tri[2]);
			}
		}
	}

	int unlocked = 0;
	for (size_t i = 0; i < loss_cut.verts.size(); ++i)
		if (!loss_cut.verts[i].locked)
			unlocked++;

	std::vector<Vec3> dirs;
	buildIcosahedronDirs(dirs);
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
		cam.resolution = loss_res;
		size_t base = rays.size();
		rays.resize(base + size_t(loss_res * loss_res));
		int n = clodLossWriteCameraRays(&cam, rays.data() + base, loss_res * loss_res);
		rays.resize(base + size_t(n));
	}
	std::vector<ClodRayHit> ref_hits(rays.size());
	if (!rays.empty())
		clodAppearanceReference(positions.data(), indices.data(), indices.size(), rays.data(), int(rays.size()), ref_hits.data());

	clodConfig lod_cfg = clodDefaultConfig(128);
	float merge_prev = lod_cfg.simplify_error_merge_previous;
	float merge_add = lod_cfg.simplify_error_merge_additive;
	float step = 1e-3f * radius;

	printf("refine mesh %s steps %d lr %.6g unlocked %d cut_tris %zu rays %zu\n",
	    meshName, steps, step, unlocked, loss_cut.indices.size() / 3, rays.size());
	fflush(stdout);

	std::vector<float> grad(loss_cut.verts.size() * 3);
	float loss = 0.f;
	if (!loss_cut.indices.empty() && !rays.empty())
		loss = clodAppearanceLossRays(
		    loss_cut.positions.data(), loss_cut.verts.size(), loss_cut.indices.data(), loss_cut.indices.size(),
		    positions.data(), indices.data(), indices.size(),
		    rays.data(), int(rays.size()), grad.data(), ref_hits.data());
	float loss_before = loss;
	printf("refine L_before %.8f\n", loss_before);
	fflush(stdout);

	for (int s = 0; s < steps; ++s)
	{
		bool finite = true;
		for (size_t i = 0; i < grad.size(); ++i)
			if (!std::isfinite(grad[i]))
				finite = false;
		if (!finite)
		{
			fprintf(stderr, "warning: non-finite appearance gradient at step %d\n", s);
			break;
		}

		for (size_t i = 0; i < loss_cut.verts.size(); ++i)
		{
			if (!loss_cut.verts[i].locked)
				continue;
			grad[i * 3 + 0] = 0.f;
			grad[i * 3 + 1] = 0.f;
			grad[i * 3 + 2] = 0.f;
		}

		std::vector<char> moved(refined.groups.size(), 0);
		for (size_t i = 0; i < loss_cut.verts.size(); ++i)
		{
			if (loss_cut.verts[i].locked)
				continue;
			int g = loss_cut.verts[i].group;
			unsigned int canonical = loss_cut.verts[i].canonical;
			if (refined.groups[size_t(g)].snapshot < 0 || remaps[size_t(g)].empty())
				continue;
			float delta[3] = {step * grad[i * 3 + 0], step * grad[i * 3 + 1], step * grad[i * 3 + 2]};
			if (delta[0] == 0.f && delta[1] == 0.f && delta[2] == 0.f)
				continue;
			std::vector<float>& snap = refined.snapshots[size_t(refined.groups[size_t(g)].snapshot)];
			const unsigned int* remap = remaps[size_t(g)].data();
			for (size_t v = 0; v < refined.vertex_count; ++v)
			{
				if (remap[v] != canonical)
					continue;
				snap[v * 3 + 0] -= delta[0];
				snap[v * 3 + 1] -= delta[1];
				snap[v * 3 + 2] -= delta[2];
				expandGroupSphere(refined.groups[size_t(g)], &snap[v * 3]);
			}
			moved[size_t(g)] = 1;
			loss_cut.positions[i * 3 + 0] -= delta[0];
			loss_cut.positions[i * 3 + 1] -= delta[1];
			loss_cut.positions[i * 3 + 2] -= delta[2];
		}

		bool any_moved = false;
		for (size_t g = 0; g < moved.size(); ++g)
			any_moved = any_moved || moved[g];
		if (any_moved)
			updateDagErrors(refined, positions, moved, merge_prev, merge_add);

		if (!loss_cut.indices.empty() && !rays.empty())
			loss = clodAppearanceLossRays(
			    loss_cut.positions.data(), loss_cut.verts.size(), loss_cut.indices.data(), loss_cut.indices.size(),
			    positions.data(), indices.data(), indices.size(),
			    rays.data(), int(rays.size()), grad.data(), ref_hits.data());
		printf("refine step %d L %.8f\n", s, loss);
		fflush(stdout);
	}

	float loss_after = loss;
	printf("refine L_after %.8f\n", loss_after);
	if (loss_after > loss_before + 1e-6f)
		fprintf(stderr, "warning: appearance loss did not decrease (%.8f -> %.8f)\n", loss_before, loss_after);

	const char* methods[] = {"stock", "diffsimp", "refined"};
	EvalBake* bakes[] = {&stock, &forward, &refined};
	int thresholds[] = {1, 2, 4};
	printf("%-8s %-8s %-4s %-7s %-10s %-11s %s\n", "mesh", "method", "thr", "iou", "depth_mae", "normal_deg", "cut_tris");
	for (int mi = 0; mi < 3; ++mi)
	{
		for (int thr : thresholds)
		{
			Metrics metrics = evalBakeAgainstRef(positions, indices, *bakes[mi], pixelThreshold(thr));
			printTableRow(meshName, methods[mi], thr, metrics);
		}
	}
	return 0;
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

static Metrics evalDepthAgainstRef(const std::vector<float>& original, const std::vector<unsigned int>& indices, const EvalBake& bake, int depth, float* out_hausdorff)
{
	Vec3 center;
	float radius;
	meshBounds(original, center, radius);

	std::vector<Vec3> dirs;
	buildIcosahedronDirs(dirs);

	float camDist = 2.5f * radius;
	CutGeom cut = assembleDepthCut(bake, original, depth);

	double iouSum = 0, depthSum = 0, normalSum = 0;
	for (int v = 0; v < kViews; ++v)
	{
		Vec3 eye = add(center, scale(dirs[v], camDist));
		Frame ref;
		rasterizeMesh(original, indices, eye, center, radius, ref);

		Frame cutFrame;
		if (!cut.indices.empty())
			rasterizeMesh(cut.positions, cut.indices, eye, center, radius, cutFrame);

		Metrics m = compareFrames(ref, cutFrame);
		iouSum += m.iou;
		depthSum += m.depth_mae;
		normalSum += m.normal_deg;
	}

	if (out_hausdorff)
	{
		if (cut.indices.empty())
			*out_hausdorff = 0.f;
		else
		{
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
			*out_hausdorff = clodSimplifyError(&mesh, src.data(), src.size(), dst.data(), dst.size());
		}
	}

	Metrics out = {};
	out.iou = iouSum / double(kViews);
	out.depth_mae = depthSum / double(kViews);
	out.normal_deg = normalSum / double(kViews);
	out.cut_tris = cut.indices.size() / 3;
	return out;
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

// Recompute conservative outgoing group errors and bounding spheres from the
// replayed snapshots and each kept group's recorded history (matching clodBuild).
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

		if (records[g].history && group.snapshot >= 0)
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

struct ChainStepLogContext
{
	std::chrono::steady_clock::time_point t0;
};

static void logChainStep(void* ctx, int step, float loss, float step_scale, int accepted)
{
	ChainStepLogContext* lc = (ChainStepLogContext*)ctx;
	double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - lc->t0).count();
	printf("chain_vjp step %d L %.8f scale %.4g accepted %d elapsed %.2fs\n",
	    step, loss, step_scale, accepted, sec);
	fflush(stdout);
}

static int refineChainMesh(
    const char* meshName,
    std::vector<float>& positions,
    std::vector<unsigned int>& indices,
    int steps,
    int loss_res,
    float anchor_weight,
    float lr_frac,
    bool lock_border)
{
	if (steps < 0)
		steps = 0;
	if (loss_res < 8)
		loss_res = 8;

	Vec3 center;
	float radius;
	meshBounds(positions, center, radius);
	const size_t nv = positions.size() / 3;

	auto t_stock0 = std::chrono::steady_clock::now();
	EvalBake stock = runBake(positions, indices, 0);
	double stock_bake_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_stock0).count();

	std::vector<diffsimp_History*> histories;
	auto t_ds0 = std::chrono::steady_clock::now();
	EvalBake forward = runBake(positions, indices, 1, &histories);
	double ds_bake_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ds0).count();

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

	// Optimise coarsened LOD cuts (depths 1..min(3, max_depth)) so gradients flow
	// through recorded DiffSimp collapse histories into base_positions.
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

	// Build multi-view rays across the 12 icosahedral cameras.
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
		cam.resolution = loss_res;
		size_t base = rays.size();
		rays.resize(base + size_t(loss_res * loss_res));
		int n = clodLossWriteCameraRays(&cam, rays.data() + base, loss_res * loss_res);
		rays.resize(base + size_t(n));
	}

	auto t_ref0 = std::chrono::steady_clock::now();
	std::vector<ClodRayHit> ref_hits(rays.size());
	if (!rays.empty())
		clodAppearanceReference(positions.data(), indices.data(), indices.size(), rays.data(), int(rays.size()), ref_hits.data());

	// Position remap welds coincident seam duplicates so they move identically.
	std::vector<unsigned int> pos_remap(nv);
	meshopt_generatePositionRemap(pos_remap.data(), positions.data(), nv, sizeof(float) * 3);

	std::vector<unsigned char> vlock(nv, 0);
	if (lock_border)
	{
		std::map<unsigned long long, int> edges;
		for (size_t i = 0; i + 2 < indices.size(); i += 3)
		{
			unsigned int v[3] = {indices[i], indices[i + 1], indices[i + 2]};
			for (int e = 0; e < 3; ++e)
			{
				unsigned int a = pos_remap[v[e]];
				unsigned int b = pos_remap[v[(e + 1) % 3]];
				if (a == b)
					continue;
				if (a > b)
					std::swap(a, b);
				unsigned long long key = (unsigned long long)a << 32 | b;
				edges[key] += 1;
			}
		}
		for (std::map<unsigned long long, int>::const_iterator it = edges.begin(); it != edges.end(); ++it)
		{
			if (it->second != 1)
				continue;
			vlock[unsigned(it->first >> 32)] = 1;
			vlock[unsigned(it->first & 0xffffffffu)] = 1;
		}
	}

	diffsimp_Mesh orig_mesh = {};
	orig_mesh.indices = indices.data();
	orig_mesh.index_count = indices.size();
	orig_mesh.vertex_positions = positions.data();
	orig_mesh.vertex_count = nv;
	orig_mesh.vertex_positions_stride = sizeof(float) * 3;

	ChainLossContext lctx = {};
	lctx.targets = &targets;
	lctx.ref_positions = &positions;
	lctx.ref_indices = &indices;
	lctx.rays = &rays;
	lctx.ref_hits = &ref_hits;
	lctx.vertex_count = nv;

	ChainStepLogContext slog = {t_ref0};
	clodChainOptimizeConfig ocfg = clodChainOptimizeDefaultConfig(steps, lr_frac * radius);
	ocfg.max_vertex_step = 0.02f * radius;
	ocfg.anchor_weight = anchor_weight;
	ocfg.max_backtracks = 6;
	ocfg.replay_parents = 1;
	ocfg.on_step = logChainStep;
	ocfg.on_step_context = &slog;

	printf("chain_vjp mesh %s stock_bake %.3fs diffsimp_bake %.3fs steps %d loss_res %d rays %zu target_depths %zu lr %.6g anchor %.4g lock_border %d\n",
	    meshName, stock_bake_s, ds_bake_s, steps, loss_res, rays.size(), targets.size(),
	    ocfg.learning_rate, ocfg.anchor_weight, lock_border ? 1 : 0);
	fflush(stdout);

	std::vector<float> base_pos = positions;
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
	    lock_border ? vlock.data() : NULL,
	    pos_remap.data(),
	    evalChainMultiCutLoss,
	    &lctx,
	    &ocfg);

	double refine_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ref0).count();
	printf("chain_vjp summary L_before %.8f L_after %.8f accepted %d/%d max_disp %.6f rms_disp %.6f refine_time %.3fs\n",
	    stats.loss_initial, stats.loss_final, stats.steps_accepted, stats.steps_taken,
	    stats.max_vertex_displacement, stats.rms_vertex_displacement, refine_s);
	fflush(stdout);

	// Copy replayed parent snapshots into refined EvalBake and recompute DAG errors.
	EvalBake refined = forward;
	std::vector<float> final_pos(nv * 3, 0.f);
	clodChainReplay(G ? opt_snap_ptrs.data() : NULL, final_pos.data(), base_pos.data(), records.data(), G, nv);
	for (size_t g = 0; g < G; ++g)
		if (refined.groups[g].snapshot >= 0)
			refined.snapshots[size_t(refined.groups[g].snapshot)] = opt_snaps[g];

	clodConfig lod_cfg = clodDefaultConfig(128);
	updateChainDagErrors(refined, records, final_pos, lod_cfg.simplify_error_merge_previous, lod_cfg.simplify_error_merge_additive);

	printf("\n--- runtime cuts (thr = 1, 2, 4 px) ---\n");
	const char* methods[] = {"stock", "diffsimp", "chain_vjp"};
	EvalBake* bakes[] = {&stock, &forward, &refined};
	int thresholds[] = {1, 2, 4};
	printf("%-8s %-9s %-4s %-7s %-10s %-11s %s\n", "mesh", "method", "thr", "iou", "depth_mae", "normal_deg", "cut_tris");
	for (int mi = 0; mi < 3; ++mi)
	{
		for (int thr : thresholds)
		{
			Metrics metrics = evalBakeAgainstRef(positions, indices, *bakes[mi], pixelThreshold(thr));
			printf("%-8s %-9s %-4d %-7.4f %-10.5f %-11.4f %zu\n",
			    meshName, methods[mi], thr, metrics.iou, metrics.depth_mae, metrics.normal_deg, metrics.cut_tris);
		}
	}

	printf("\n--- matched LOD depths (apples-to-apples triangle budget) ---\n");
	printf("%-8s %-9s %-5s %-7s %-10s %-11s %-8s %s\n", "mesh", "method", "depth", "iou", "depth_mae", "normal_deg", "tris", "hausdorff");
	int max_eval_depth = std::min(4, max_depth);
	for (int d = 0; d <= max_eval_depth; ++d)
	{
		for (int mi = 0; mi < 3; ++mi)
		{
			float hd = 0.f;
			Metrics metrics = evalDepthAgainstRef(positions, indices, *bakes[mi], d, &hd);
			if (metrics.cut_tris == 0)
				continue;
			printf("%-8s %-9s %-5d %-7.4f %-10.5f %-11.4f %-8zu %.5f\n",
			    meshName, methods[mi], d, metrics.iou, metrics.depth_mae, metrics.normal_deg, metrics.cut_tris, hd);
		}
	}

	for (size_t i = 0; i < histories.size(); ++i)
		diffsimp_historyDestroy(histories[i]);
	return 0;
}

static void usage()
{
	fprintf(stderr, "usage: clusterlod_eval [--self-test] [--obj path] [--sphere] [--refine|--refine-chain] [--steps n] [--loss-res n] [--anchor w] [--lr frac] [--lock-border]\n");
}

int main(int argc, char** argv)
{
	bool self_test = false;
	bool run_sphere = false;
	bool refine = false;
	bool refine_chain = false;
	bool lock_border = false;
	int steps = 50;
	bool steps_set = false;
	int loss_res = 32;
	float anchor_weight = 0.f;
	float lr_frac = 0.005f;
	const char* obj_path = NULL;

	for (int i = 1; i < argc; ++i)
	{
		if (strcmp(argv[i], "--self-test") == 0)
			self_test = true;
		else if (strcmp(argv[i], "--sphere") == 0)
			run_sphere = true;
		else if (strcmp(argv[i], "--refine") == 0)
			refine = true;
		else if (strcmp(argv[i], "--refine-chain") == 0)
			refine_chain = true;
		else if (strcmp(argv[i], "--lock-border") == 0)
			lock_border = true;
		else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc)
		{
			steps = atoi(argv[++i]);
			steps_set = true;
		}
		else if (strcmp(argv[i], "--loss-res") == 0 && i + 1 < argc)
			loss_res = atoi(argv[++i]);
		else if (strcmp(argv[i], "--anchor") == 0 && i + 1 < argc)
			anchor_weight = float(atof(argv[++i]));
		else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc)
			lr_frac = float(atof(argv[++i]));
		else if (strcmp(argv[i], "--obj") == 0 && i + 1 < argc)
			obj_path = argv[++i];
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

	if (refine_chain && !steps_set)
		steps = 10;

	if (self_test)
		return runSelfTest() ? 0 : 1;

	if (!obj_path && !run_sphere)
	{
		usage();
		return 1;
	}

	int status = 0;
	if (obj_path)
	{
		std::vector<float> positions;
		std::vector<unsigned int> indices;
		if (!loadObj(obj_path, positions, indices))
			return 1;
		if (refine_chain)
			status |= refineChainMesh("pirate", positions, indices, steps, loss_res, anchor_weight, lr_frac, lock_border);
		else if (refine)
			status |= refineMesh("pirate", positions, indices, steps);
		else
			status |= evalMesh("pirate", positions, indices);
		printf("\n");
	}

	if (run_sphere)
	{
		std::vector<float> positions;
		std::vector<unsigned int> indices;
		buildBumpySphere(positions, indices, 2);
		if (refine_chain)
			status |= refineChainMesh("sphere", positions, indices, steps, loss_res, anchor_weight, lr_frac, lock_border);
		else if (refine)
			status |= refineMesh("sphere", positions, indices, steps);
		else
			status |= evalMesh("sphere", positions, indices);
	}

	return status;
}