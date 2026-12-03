// Multi-view silhouette / depth / normal evaluation for clusterlod CLOD cuts.
// Depth at triangle pixels uses affine interpolation in screen space (not 1/z).

#define CLUSTERLOD_IMPLEMENTATION
#include "meshoptimizer.h"
#include "clusterlod.h"
#include "clusterlod_diffsimp.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static EvalBake runBake(const std::vector<float>& positions, const std::vector<unsigned int>& indices, int mode)
{
	clodMesh mesh = {};
	mesh.indices = indices.data();
	mesh.index_count = indices.size();
	mesh.vertex_count = positions.size() / 3;
	mesh.vertex_positions = positions.data();
	mesh.vertex_positions_stride = sizeof(float) * 3;

	clodConfig config = clodDefaultConfig(128);
	clodDiffsimpContext diff_ctx = {};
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
	auto midpoint = [&](unsigned int a, unsigned int b) -> unsigned int {
		Vec3 va = verts[a];
		Vec3 vb = verts[b];
		Vec3 mid = norm(scale(add(va, vb), 0.5f));
		unsigned int idx = (unsigned int)verts.size();
		verts.push_back(mid);
		return idx;
	};

	for (int level = 0; level < levels; ++level)
	{
		std::vector<unsigned int> next;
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
	    {0, 8, 4}, {0, 4, 1}, {0, 1, 9}, {0, 9, 5}, {0, 5, 8},
	    {8, 5, 10}, {5, 9, 2}, {9, 1, 6}, {1, 4, 7}, {4, 8, 11},
	    {10, 2, 7}, {2, 6, 11}, {6, 7, 10}, {7, 11, 2}, {10, 7, 6},
	    {3, 11, 6}, {3, 6, 2}, {3, 2, 10}, {3, 10, 5}, {3, 5, 11},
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

static void usage()
{
	fprintf(stderr, "usage: clusterlod_eval [--self-test] [--obj path] [--sphere]\n");
}

int main(int argc, char** argv)
{
	bool self_test = false;
	bool run_sphere = false;
	const char* obj_path = NULL;

	for (int i = 1; i < argc; ++i)
	{
		if (strcmp(argv[i], "--self-test") == 0)
			self_test = true;
		else if (strcmp(argv[i], "--sphere") == 0)
			run_sphere = true;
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
		status |= evalMesh("pirate", positions, indices);
		printf("\n");
	}

	if (run_sphere)
	{
		std::vector<float> positions;
		std::vector<unsigned int> indices;
		buildBumpySphere(positions, indices, 2);
		status |= evalMesh("sphere", positions, indices);
	}

	return status;
}