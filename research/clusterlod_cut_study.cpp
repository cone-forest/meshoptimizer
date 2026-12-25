// Cluster LOD cut-cost study: paired views, analytic estimators, local regrouping.
// Research-only. Does not change stock clodDefaultConfig or the frozen evaluator.
#define _USE_MATH_DEFINES
#include "meshoptimizer.h"
#include "clusterlod.h"
#include "clusterlod_cut_gate.h"
#include "clusterlod_diffsimp.h"
#include "clusterlod_regroup.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <cmath>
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
static const float kRadii[] = {1.5f, 2.5f, 5.f, 10.f};
static const int kRadiusCount = 4;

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

struct Metrics
{
	double iou, depth_mae, normal_deg;
	size_t cut_tris, cut_clusters, cut_vertices;
	int empty;
};

struct ViewRow
{
	std::string asset, variant, mode;
	int pass, view, thr_label;
	float radius_mul, threshold, fovy, viewport;
	Metrics m;
	std::string cut_hash;
};

struct Asset
{
	std::string name, path, family, split;
	MeshInput mesh;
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
	return l <= 0.f ? v3(0, 0, 1) : scale(a, 1.f / l);
}

static double nowSec()
{
	using clock = std::chrono::steady_clock;
	static const auto t0 = clock::now();
	return std::chrono::duration<double>(clock::now() - t0).count();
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

static Vec3 transformPoint(const float m[16], Vec3 p)
{
	return {m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12], m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13], m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14]};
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
	int x0 = (int)floorf(minx), x1 = (int)ceilf(maxx), y0 = (int)floorf(miny), y1 = (int)ceilf(maxy);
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
			float z = w0 * invA * v0.sz + w1 * invA * v1.sz + w2 * invA * v2.sz;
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
	for (size_t i = 0; i + 2 < indices.size(); i += 3)
	{
		Vec3 p[3];
		for (int k = 0; k < 3; ++k)
		{
			unsigned int v = indices[i + k];
			p[k] = {positions[v * 3 + 0], positions[v * 3 + 1], positions[v * 3 + 2]};
		}
		Vec3 faceNormal = norm(cross(sub(p[1], p[0]), sub(p[2], p[0])));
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
			float ndcX = cotHalf * vv.x / z;
			float ndcY = cotHalf * vv.y / z;
			if (ndcX < -1.f || ndcX > 1.f || ndcY < -1.f || ndcY > 1.f)
			{
				ok = false;
				break;
			}
			sv[k].sx = (ndcX * 0.5f + 0.5f) * float(kW);
			sv[k].sy = (1.f - (ndcY * 0.5f + 0.5f)) * float(kH);
			sv[k].sz = z;
		}
		if (ok)
			rasterizeTriangle(frame, sv[0], sv[1], sv[2], faceNormal);
	}
}

static Metrics compareFrames(const Frame& ref, const Frame& cut)
{
	size_t inter = 0, uni = 0, depthCount = 0, normalCount = 0;
	double depthSum = 0, normalSum = 0;
	for (int i = 0; i < kW * kH; ++i)
	{
		bool r = ref.cover[i] != 0, c = cut.cover[i] != 0;
		if (r || c)
		{
			depthCount++;
			depthSum += fabsf((r ? ref.depth[i] : 0.f) - (c ? cut.depth[i] : 0.f));
			uni++;
		}
		if (r && c)
		{
			inter++;
			Vec3 rn = {ref.normal[i * 3], ref.normal[i * 3 + 1], ref.normal[i * 3 + 2]};
			Vec3 cn = {cut.normal[i * 3], cut.normal[i * 3 + 1], cut.normal[i * 3 + 2]};
			float d = dot(rn, cn);
			d = d < -1.f ? -1.f : (d > 1.f ? 1.f : d);
			normalSum += acosf(d) * (180.f / float(M_PI));
			normalCount++;
		}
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
	float raw[12][3] = {{0, 1, t}, {0, 1, -t}, {0, -1, t}, {0, -1, -t}, {1, t, 0}, {1, -t, 0}, {-1, t, 0}, {-1, -t, 0}, {t, 0, 1}, {t, 0, -1}, {-t, 0, 1}, {-t, 0, -1}};
	dirs.resize(12);
	for (int i = 0; i < 12; ++i)
		dirs[i] = norm(v3(raw[i][0], raw[i][1], raw[i][2]));
}

static float pixelThreshold(int pixels) { return float(pixels) * 1e-3f; }

static float boundsErrorF(const clodBounds& bounds, float cx, float cy, float cz, float proj, float znear)
{
	float dx = bounds.center[0] - cx, dy = bounds.center[1] - cy, dz = bounds.center[2] - cz;
	float d = sqrtf(dx * dx + dy * dy + dz * dz) - bounds.radius;
	return bounds.error / (d > znear ? d : znear) * (proj * 0.5f);
}

static double boundsErrorD(const clodBounds& bounds, double cx, double cy, double cz, double proj, double znear)
{
	double dx = double(bounds.center[0]) - cx, dy = double(bounds.center[1]) - cy, dz = double(bounds.center[2]) - cz;
	double d = sqrt(dx * dx + dy * dy + dz * dz) - double(bounds.radius);
	double e = bounds.error == FLT_MAX ? 1e300 : double(bounds.error);
	return e / (d > znear ? d : znear) * (proj * 0.5);
}

struct CutSel
{
	std::vector<unsigned int> indices;
	std::vector<int> cluster_ids;
	size_t triangles, clusters, vertices;
	std::string hash;
};

static void selectCut(const LodBake& bake, float cx, float cy, float cz, float proj, float znear, float threshold, CutSel& cut, bool use_double)
{
	cut.indices.clear();
	cut.cluster_ids.clear();
	cut.triangles = cut.clusters = cut.vertices = 0;
	std::vector<unsigned char> seen_v;
	unsigned long long h = 1469598103934665603ull;
	int cid = 0;
	for (size_t g = 0; g < bake.groups.size(); ++g)
	{
		const LodGroup& group = bake.groups[g];
		for (size_t c = 0; c < group.clusters.size(); ++c, ++cid)
		{
			const LodCluster& cluster = group.clusters[c];
			bool refinedOk, groupOver;
			if (use_double)
			{
				refinedOk = cluster.refined < 0 || boundsErrorD(bake.groups[size_t(cluster.refined)].simplified, cx, cy, cz, proj, znear) <= threshold;
				groupOver = boundsErrorD(group.simplified, cx, cy, cz, proj, znear) > threshold;
			}
			else
			{
				refinedOk = cluster.refined < 0 || boundsErrorF(bake.groups[size_t(cluster.refined)].simplified, cx, cy, cz, proj, znear) <= threshold;
				groupOver = boundsErrorF(group.simplified, cx, cy, cz, proj, znear) > threshold;
			}
			if (!(refinedOk && groupOver))
				continue;
			cut.cluster_ids.push_back(cid);
			cut.indices.insert(cut.indices.end(), cluster.indices.begin(), cluster.indices.end());
			cut.triangles += cluster.indices.size() / 3;
			cut.clusters++;
			h ^= (unsigned long long)cid + 0x9e3779b97f4a7c15ull;
			h *= 1099511628211ull;
		}
	}
	std::vector<int> local;
	// unique vertices
	std::map<unsigned int, char> uniq;
	for (size_t i = 0; i < cut.indices.size(); ++i)
		uniq[cut.indices[i]] = 1;
	cut.vertices = uniq.size();
	char buf[32];
	snprintf(buf, sizeof(buf), "%016llx", h);
	cut.hash = buf;
}

static void assembleSnapshots(const LodBake& bake, const std::vector<float>& original, const CutSel& cut, std::vector<float>& positions)
{
	positions = original;
	std::vector<char> want(1, 0);
	int cid = 0;
	size_t sel = 0;
	for (size_t g = 0; g < bake.groups.size(); ++g)
	{
		const LodGroup& group = bake.groups[g];
		for (size_t c = 0; c < group.clusters.size(); ++c, ++cid)
		{
			if (sel >= cut.cluster_ids.size() || cut.cluster_ids[sel] != cid)
				continue;
			sel++;
			if (group.snapshot < 0)
				continue;
			const std::vector<float>& snap = bake.snapshots[size_t(group.snapshot)];
			for (unsigned int idx : group.clusters[c].indices)
			{
				positions[idx * 3 + 0] = snap[idx * 3 + 0];
				positions[idx * 3 + 1] = snap[idx * 3 + 1];
				positions[idx * 3 + 2] = snap[idx * 3 + 2];
			}
		}
	}
}

static LodBake bakeMode(const MeshInput& mesh, int mode, const clodConfig& config)
{
	if (mode == 0)
		return regroupBakeStock(mesh, config);

	clodConfig cfg = config;
	clodDiffsimpContext diff_ctx = {};
	diff_ctx.snap_to_survivor = mode == 2 ? 1 : 0;
	clodUseDiffsimp(&cfg, &diff_ctx);
	return regroupBakeStock(mesh, cfg);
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

static clodConfig rejectedHeavyConfig()
{
	clodConfig c = incumbentConfig();
	c.cluster_split_factor = 4.f;
	c.simplify_error_merge_previous = 2.5f;
	c.simplify_error_merge_additive = 0.3f;
	return c;
}

struct GroupEvent
{
	double bx, by, bz, radius, error, s, L;
	int terminal;
};

static GroupEvent makeEvent(const clodBounds& b, Vec3 origin, double k, double tau, double znear)
{
	GroupEvent e = {};
	e.bx = b.center[0];
	e.by = b.center[1];
	e.bz = b.center[2];
	e.radius = b.radius;
	e.error = b.error;
	double dx = e.bx - origin.x, dy = e.by - origin.y, dz = e.bz - origin.z;
	e.s = sqrt(dx * dx + dy * dy + dz * dz);
	e.terminal = b.error == FLT_MAX;
	if (e.terminal)
	{
		e.L = 1e300;
		return e;
	}
	if (!(tau > 0.0) || !(b.error > 0.f))
	{
		e.L = b.error > 0.f ? 1e300 : -1.0;
		return e;
	}
	double h = k * double(b.error) / tau;
	if (h <= znear)
		e.L = -1.0;
	else
		e.L = double(b.radius) + h;
	return e;
}

static double capFraction(double d, double s, double L)
{
	if (L < 0.0)
		return 0.0;
	if (L > 1e200)
		return 1.0;
	if (d * s == 0.0)
		return fabs(d - s) < L ? 1.0 : 0.0;
	double p = (L * L - (d - s) * (d - s)) / (4.0 * d * s);
	if (p < 0.0)
		return 0.0;
	if (p > 1.0)
		return 1.0;
	return p;
}

struct Estimate
{
	double triangles, clusters, vertices;
	double a0_tris, a1_tris, a2_tris;
	int nesting_fail;
};

static Estimate estimateBake(const LodBake& bake, const MeshInput& mesh, float tau)
{
	Vec3 origin;
	float radius;
	meshBounds(mesh.positions, origin, radius);
	float fovy = kFovyDeg * float(M_PI) / 180.f;
	double proj = 1.0 / tan(double(fovy) * 0.5);
	double k = proj * 0.5;
	double znear = 0.01 * double(radius);

	std::vector<GroupEvent> events(bake.groups.size());
	for (size_t g = 0; g < bake.groups.size(); ++g)
		events[g] = makeEvent(bake.groups[g].simplified, origin, k, tau, znear);

	Estimate out = {};
	int cid = 0;
	double stored_tris = 0;
	for (size_t g = 0; g < bake.groups.size(); ++g)
		for (size_t c = 0; c < bake.groups[g].clusters.size(); ++c, ++cid)
			stored_tris += bake.groups[g].clusters[c].indices.size() / 3.0;
	out.a0_tris = stored_tris;

	// A2 / nested identity over discrete radii with equal weights.
        double a2_sum = 0, wsum = 0;
	int nesting_fail = 0;
	for (int ri = 0; ri < kRadiusCount; ++ri)
	{
		double d = double(kRadii[ri]) * double(radius);
		std::vector<double> Pg(bake.groups.size(), 0.0);
		for (size_t g = 0; g < bake.groups.size(); ++g)
			Pg[g] = capFraction(d, events[g].s, events[g].L);

		double tri = 0, ncl = 0, nv = 0;
		cid = 0;
		for (size_t g = 0; g < bake.groups.size(); ++g)
		{
			for (size_t c = 0; c < bake.groups[g].clusters.size(); ++c, ++cid)
			{
				const LodCluster& cl = bake.groups[g].clusters[c];
				double Pc;
				if (cl.refined < 0)
					Pc = Pg[g];
				else
				{
					const GroupEvent& eg = events[g];
					const GroupEvent& er = events[size_t(cl.refined)];
					double dx = eg.bx - er.bx, dy = eg.by - er.by, dz = eg.bz - er.bz;
					double sep = sqrt(dx * dx + dy * dy + dz * dz);
					bool nested = er.L < 0.0 || eg.terminal || (er.L > 0 && eg.L > 0 && sep + er.L <= eg.L + 1e-5);
					if (!nested)
					{
						nesting_fail++;
						// Joint predicate on the same discrete cameras used by the exact cut.
						std::vector<Vec3> dirs;
						buildIcosahedronDirs(dirs);
						double hits = 0;
						int samples = 0;
						float camDist = float(d);
						for (int v = 0; v < kViews; ++v)
						{
							Vec3 eye = add(origin, scale(dirs[v], camDist));
							bool refinedOk = boundsErrorF(bake.groups[size_t(cl.refined)].simplified, eye.x, eye.y, eye.z, float(proj), float(znear)) <= tau;
							bool groupOver = boundsErrorF(bake.groups[g].simplified, eye.x, eye.y, eye.z, float(proj), float(znear)) > tau;
							if (refinedOk && groupOver)
								hits += 1.0;
							samples++;
						}
						Pc = samples ? hits / samples : 0.0;
					}
					else
					{
						Pc = Pg[g] - Pg[size_t(cl.refined)];
						if (Pc < 0.0)
							Pc = 0.0;
					}
				}
				double wtri = cl.indices.size() / 3.0;
				tri += Pc * wtri;
				ncl += Pc;
				std::map<unsigned int, char> uniq;
				for (size_t i = 0; i < cl.indices.size(); ++i)
					uniq[cl.indices[i]] = 1;
				nv += Pc * double(uniq.size());
			}
		}
		a2_sum += tri;
		out.clusters += ncl;
		out.vertices += nv;

		// A1 concentric log-distance is not used per radius; accumulate later.
		wsum += 1.0;
	}
	out.a2_tris = wsum ? a2_sum / wsum : 0.0;
	out.triangles = out.a2_tris;
	out.nesting_fail = nesting_fail;

	// A1: concentric nested events using distance from origin, log-uniform over [1.5R, 10R].
	double dmin = 1.5 * double(radius), dmax = 10.0 * double(radius);
	double logspan = log(dmax / dmin);
	double a1 = 0.0;
	cid = 0;
	for (size_t g = 0; g < bake.groups.size(); ++g)
	{
		for (size_t c = 0; c < bake.groups[g].clusters.size(); ++c, ++cid)
		{
			const LodCluster& cl = bake.groups[g].clusters[c];
			auto interval = [&](const GroupEvent& e, double& lo, double& hi) {
				if (e.terminal)
				{
					lo = 0;
					hi = 1e300;
					return;
				}
				if (e.L < 0)
				{
					lo = 1;
					hi = 0;
					return;
				}
				lo = 0;
				hi = e.L; // concentric camera distance from origin ~ distance to bound roughly
			};
			double glo, ghi, rlo = 0, rhi = 0;
			interval(events[g], glo, ghi);
			if (cl.refined >= 0)
				interval(events[size_t(cl.refined)], rlo, rhi);
			double a = std::max(dmin, rhi); // active when farther than refined event
			double b = std::min(dmax, ghi);
			double p = 0.0;
			if (b > a && a > 0.0 && logspan > 0.0)
				p = log(b / a) / logspan;
			if (p < 0.0)
				p = 0.0;
			if (p > 1.0)
				p = 1.0;
			a1 += p * (cl.indices.size() / 3.0);
		}
	}
	out.a1_tris = a1;
	return out;
}

static double percentile(std::vector<double> v, double p)
{
	if (v.empty())
		return 0.0;
	std::sort(v.begin(), v.end());
	double idx = p * double(v.size() - 1);
	size_t i = size_t(idx);
	double f = idx - double(i);
	if (i + 1 < v.size())
		return v[i] * (1.0 - f) + v[i + 1] * f;
	return v[i];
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

static FILE* openOut(const std::string& path)
{
	FILE* f = fopen(path.c_str(), "wb");
	if (!f)
		fprintf(stderr, "failed to write %s\n", path.c_str());
	return f;
}

struct FloorRow
{
	double iou, depth, normal;
	int cut_tris;
};

static bool loadFloors(const char* path, std::map<std::string, FloorRow>& floors)
{
	FILE* f = fopen(path, "rb");
	if (!f)
		return false;
	std::string json;
	char buf[4096];
	while (size_t n = fread(buf, 1, sizeof(buf), f))
		json.append(buf, n);
	fclose(f);
	// Tiny parser for the captured floors.json stock/diffsimp blocks.
	const char* meshes[] = {"spot", "teapot", "bunny", "dragon"};
	const char* methods[] = {"stock", "diffsimp"};
	const char* thrs[] = {"1", "2", "4"};
	for (const char* mesh : meshes)
	{
		std::string mkey = std::string("\"") + mesh + "\"";
		size_t mp = json.find(mkey);
		if (mp == std::string::npos)
			continue;
		for (const char* method : methods)
		{
			std::string meth = std::string("\"") + method + "\"";
			size_t sp = json.find(meth, mp);
			if (sp == std::string::npos)
				continue;
			for (const char* thr : thrs)
			{
				std::string tkey = std::string("\"") + thr + "\"";
				size_t tp = json.find(tkey, sp);
				if (tp == std::string::npos)
					continue;
				FloorRow row = {};
				sscanf(json.c_str() + tp, "\"%*[^}]");
				const char* s = json.c_str() + tp;
				const char* iou = strstr(s, "\"iou\"");
				const char* dep = strstr(s, "\"depth_mae\"");
				const char* nor = strstr(s, "\"normal_deg\"");
				const char* cut = strstr(s, "\"cut_tris\"");
				if (iou)
					row.iou = atof(iou + 6);
				if (dep)
					row.depth = atof(dep + 12);
				if (nor)
					row.normal = atof(nor + 13);
				if (cut)
					row.cut_tris = atoi(cut + 11);
				floors[std::string(mesh) + "/" + method + "/" + thr] = row;
			}
		}
	}
	return !floors.empty();
}

struct Variant
{
	std::string name, arm, mode_name;
	int mode;
	clodConfig config;
	std::vector<RegroupEdit> edits;
};

static bool bakeVariant(const Asset& asset, const Variant& var, LodBake& bake, std::string* error)
{
	if (!var.edits.empty())
	{
		bake = regroupBakeEdited(asset.mesh, var.config, var.edits, error);
		return error && error->empty() ? !bake.groups.empty() : bake.groups.size() > 0 && (!error || error->empty());
	}
	if (var.mode == 0)
		bake = regroupBakeStock(asset.mesh, var.config);
	else
		bake = bakeMode(asset.mesh, var.mode, var.config);
	return !bake.groups.empty();
}

static void evalViews(const Asset& asset, const Variant& var, const LodBake& bake, int pass, bool full_radii, bool raster, std::vector<ViewRow>& rows)
{
	Vec3 center;
	float radius;
	meshBounds(asset.mesh.positions, center, radius);
	std::vector<Vec3> dirs;
	buildIcosahedronDirs(dirs);
	float fovy = kFovyDeg * float(M_PI) / 180.f;
	float proj = 1.f / tanf(fovy * 0.5f);
	float znear = 0.01f * radius;
	int rcount = full_radii ? kRadiusCount : 1;
	const float* radii = full_radii ? kRadii : kRadii + 1; // legacy 2.5R is index 1

	std::map<std::pair<int, int>, Frame> refs; // (radius_index_or_legacy, view)
	for (int ri = 0; ri < rcount; ++ri)
	{
		float camDist = radii[ri] * radius;
		for (int v = 0; v < kViews; ++v)
		{
			Vec3 eye = add(center, scale(dirs[v], camDist));
			Frame ref;
			rasterizeMesh(asset.mesh.positions, asset.mesh.indices, eye, center, radius, ref);
			refs[std::make_pair(ri, v)] = ref;
		}
	}

	for (int ti = 0; ti < 3; ++ti)
	{
		int thr = kThresholds[ti];
		float t = pixelThreshold(thr);
		for (int ri = 0; ri < rcount; ++ri)
		{
			float camDist = radii[ri] * radius;
			for (int v = 0; v < kViews; ++v)
			{
				Vec3 eye = add(center, scale(dirs[v], camDist));
				CutSel cut;
				selectCut(bake, eye.x, eye.y, eye.z, proj, znear, t, cut, false);
				ViewRow row = {};
				row.asset = asset.name;
				row.variant = var.name;
				row.mode = var.mode_name;
				row.pass = pass;
				row.view = v;
				row.thr_label = thr;
				row.radius_mul = radii[ri];
				row.threshold = t;
				row.fovy = kFovyDeg;
				row.viewport = float(kH);
				row.cut_hash = cut.hash;
				row.m.cut_tris = cut.triangles;
				row.m.cut_clusters = cut.clusters;
				row.m.cut_vertices = cut.vertices;
				row.m.empty = cut.indices.empty() ? 1 : 0;
				if (raster)
				{
					std::vector<float> pos;
					assembleSnapshots(bake, asset.mesh.positions, cut, pos);
					Frame cutFrame;
					if (!cut.indices.empty())
						rasterizeMesh(pos, cut.indices, eye, center, radius, cutFrame);
					Metrics m = compareFrames(refs[std::make_pair(ri, v)], cutFrame);
					row.m.iou = m.iou;
					row.m.depth_mae = m.depth_mae;
					row.m.normal_deg = m.normal_deg;
				}
				rows.push_back(row);
			}
		}
	}
}

static void writeViews(FILE* f, const std::vector<ViewRow>& rows)
{
	for (const ViewRow& r : rows)
	{
		fprintf(f, "%s,%s,%s,%d,%d,%.3f,%d,%.6f,%.1f,%.0f,%.6f,%.6f,%.4f,%zu,%zu,%zu,%d,%s\n",
		    r.asset.c_str(), r.variant.c_str(), r.mode.c_str(), r.pass, r.view, r.radius_mul, r.thr_label, r.threshold, r.fovy, r.viewport,
		    r.m.iou, r.m.depth_mae, r.m.normal_deg, r.m.cut_tris, r.m.cut_clusters, r.m.cut_vertices, r.m.empty, r.cut_hash.c_str());
	}
}

static void summarizeLegacy(const std::vector<ViewRow>& rows, const std::string& asset, const std::string& variant, int thr, double& iou, double& depth, double& normal, size_t& cut0, double& cut_mean, double& cut_p95, double& cut_max)
{
	std::vector<double> ious, cuts;
	double ds = 0, ns = 0;
	cut0 = 0;
	int n = 0;
	for (const ViewRow& r : rows)
	{
		if (r.asset != asset || r.variant != variant || r.thr_label != thr || fabsf(r.radius_mul - 2.5f) > 1e-4f)
			continue;
		if (r.view == 0)
			cut0 = r.m.cut_tris;
		ious.push_back(r.m.iou);
		cuts.push_back(double(r.m.cut_tris));
		ds += r.m.depth_mae;
		ns += r.m.normal_deg;
		n++;
	}
	iou = ious.empty() ? 0 : 0;
	double is = 0;
	for (double x : ious)
		is += x;
	iou = n ? is / n : 0;
	depth = n ? ds / n : 0;
	normal = n ? ns / n : 0;
	double cs = 0;
	for (double x : cuts)
		cs += x;
	cut_mean = n ? cs / n : 0;
	cut_p95 = percentile(cuts, 0.95);
	cut_max = cuts.empty() ? 0 : *std::max_element(cuts.begin(), cuts.end());
}

static int cmdSelfTest(const std::string& outdir)
{
	MeshInput sphere;
	// reuse a tiny mesh: teapot if present else fail later
	Asset a;
	a.name = "spot";
	a.path = "research/meshes/spot.obj";
	if (!loadObj(a.path.c_str(), a.mesh))
	{
		fprintf(stderr, "self-test: cannot load spot\n");
		return 1;
	}
	clodConfig cfg = clodDefaultConfig(128);
	LodBake stock = regroupBakeStock(a.mesh, cfg);
	std::string err;
	LodBake noop = regroupBakeEdited(a.mesh, cfg, {}, &err);
	if (regroupBakeHash(stock) != regroupBakeHash(noop))
	{
		fprintf(stderr, "self-test: empty edit hash mismatch %s vs %s\n", regroupBakeHash(stock).c_str(), regroupBakeHash(noop).c_str());
		return 1;
	}

	Vec3 center;
	float radius;
	meshBounds(a.mesh.positions, center, radius);
	std::vector<Vec3> dirs;
	buildIcosahedronDirs(dirs);
	float fovy = kFovyDeg * float(M_PI) / 180.f;
	float proj = 1.f / tanf(fovy * 0.5f);
	float znear = 0.01f * radius;
	int mismatches = 0;
	for (int thr : kThresholds)
	{
		float t = pixelThreshold(thr);
		for (int v = 0; v < kViews; ++v)
		{
			Vec3 eye = add(center, scale(dirs[v], 2.5f * radius));
			CutSel fcut, dcut;
			selectCut(stock, eye.x, eye.y, eye.z, proj, znear, t, fcut, false);
			selectCut(stock, eye.x, eye.y, eye.z, proj, znear, t, dcut, true);
			if (fcut.cluster_ids != dcut.cluster_ids)
			{
				// float remains the reference; record disagreement
				mismatches++;
			}
			// owner & ~refined bitset
			std::vector<int> bits;
			int cid = 0;
			for (size_t g = 0; g < stock.groups.size(); ++g)
			{
				bool over = boundsErrorF(stock.groups[g].simplified, eye.x, eye.y, eye.z, proj, znear) > t;
				for (size_t c = 0; c < stock.groups[g].clusters.size(); ++c, ++cid)
				{
					int refined = stock.groups[g].clusters[c].refined;
					bool refinedOk = refined < 0 || !(boundsErrorF(stock.groups[size_t(refined)].simplified, eye.x, eye.y, eye.z, proj, znear) > t);
					if (over && refinedOk)
						bits.push_back(cid);
				}
			}
			if (bits != fcut.cluster_ids)
			{
				fprintf(stderr, "self-test: bitset cut mismatch view %d thr %d\n", v, thr);
				return 1;
			}
		}
	}

	FILE* f = openOut(outdir + "/self_test.json");
	if (!f)
		return 1;
	fprintf(f, "{\"noop_hash\":\"%s\",\"float_double_cut_disagreements\":%d,\"groups\":%zu,\"depth0\":%d}\n",
	    regroupBakeHash(stock).c_str(), mismatches, stock.groups.size(), stock.depth0_group_count);
	fclose(f);
	printf("self-test ok noop=%s float_double_disagreements=%d groups=%zu\n", regroupBakeHash(stock).c_str(), mismatches, stock.groups.size());
	return 0;
}

static int cmdBaseline(const std::string& outdir, const std::vector<Asset>& assets)
{
	mkdirp(outdir);
	FILE* views = openOut(outdir + "/views.csv");
	if (!views)
		return 1;
	fprintf(views, "asset,variant,mode,pass,view,radius_mul,thr,threshold,fovy,viewport,iou,depth_mae,normal_deg,cut_tris,cut_clusters,cut_vertices,empty,cut_hash\n");

	std::map<std::string, FloorRow> floors;
	loadFloors("research/experiments/clod-cut-20261225/captured/floors.json", floors);

	FILE* trials = openOut(outdir + "/trials.jsonl");
	FILE* summary = openOut(outdir + "/baseline_summary.csv");
	fprintf(summary, "asset,variant,thr,iou,depth_mae,normal_deg,legacy_cut_tris,mean_cut_tris,p95_cut_tris,max_cut_tris,q0_stock_floor,rank_legacy,rank_mean\n");

	std::vector<Variant> vars;
	{
		Variant v;
		v.config = clodDefaultConfig(128);
		v.mode = 0;
		v.mode_name = "stock";
		v.name = "stock";
		v.arm = "B0";
		vars.push_back(v);
		v.mode = 1;
		v.mode_name = "diffsimp";
		v.name = "diffsimp";
		v.arm = "mode";
		vars.push_back(v);
		v.mode = 2;
		v.mode_name = "snap";
		v.name = "snap";
		vars.push_back(v);
		v.mode = 0;
		v.mode_name = "stock";
		v.config = incumbentConfig();
		v.name = "incumbent";
		v.arm = "B1";
		vars.push_back(v);
		v.config = rejectedHeavyConfig();
		v.name = "rejected_heavy";
		v.arm = "rejected";
		vars.push_back(v);
	}

	int ranking_reversals = 0, ranking_pairs = 0;
	for (int pass = 0; pass < 2; ++pass)
	{
		for (const Asset& asset : assets)
		{
			std::vector<std::pair<std::string, size_t>> legacy_rank, mean_rank;
			for (const Variant& var : vars)
			{
				double t0 = nowSec();
				std::string err;
				LodBake bake;
				if (!bakeVariant(asset, var, bake, &err))
				{
					fprintf(trials, "{\"asset\":\"%s\",\"variant\":\"%s\",\"pass\":%d,\"valid\":false,\"reason\":\"%s\"}\n",
					    asset.name.c_str(), var.name.c_str(), pass, err.c_str());
					continue;
				}
				std::string hash = regroupBakeHash(bake);
				std::vector<ViewRow> rows;
				evalViews(asset, var, bake, pass, true, true, rows);
				writeViews(views, rows);
				fflush(views);

				Estimate est = estimateBake(bake, asset.mesh, pixelThreshold(2));
				fprintf(trials,
				    "{\"trial\":\"%s/%s/p%d\",\"asset\":\"%s\",\"variant\":\"%s\",\"arm\":\"%s\",\"mode\":\"%s\",\"pass\":%d,\"valid\":true,\"hash\":\"%s\",\"groups\":%zu,\"depth0_groups\":%d,\"seconds\":%.3f,\"a0\":%.2f,\"a1\":%.2f,\"a2\":%.2f,\"nesting_fail\":%d}\n",
				    asset.name.c_str(), var.name.c_str(), pass, asset.name.c_str(), var.name.c_str(), var.arm.c_str(), var.mode_name.c_str(), pass, hash.c_str(),
				    bake.groups.size(), bake.depth0_group_count, nowSec() - t0, est.a0_tris, est.a1_tris, est.a2_tris, est.nesting_fail);
				fflush(trials);

				if (pass == 0)
				{
					for (int thr : kThresholds)
					{
						double iou, depth, normal, mean, p95, mx;
						size_t cut0;
						summarizeLegacy(rows, asset.name, var.name, thr, iou, depth, normal, cut0, mean, p95, mx);
						std::string floor_key = asset.name + "/stock/" + std::to_string(thr);
						int q0 = 0;
						auto it = floors.find(floor_key);
						if (it != floors.end())
						{
							q0 = (iou >= it->second.iou - 1e-4) && (depth <= it->second.depth + 1e-5) && (normal <= it->second.normal + 1e-3);
						}
						fprintf(summary, "%s,%s,%d,%.6f,%.6f,%.4f,%zu,%.2f,%.2f,%.2f,%d,,\n",
						    asset.name.c_str(), var.name.c_str(), thr, iou, depth, normal, cut0, mean, p95, mx, q0);
						if (thr == 2)
						{
							legacy_rank.push_back({var.name, cut0});
							mean_rank.push_back({var.name, size_t(mean + 0.5)});
						}
					}
				}
				printf("baseline pass %d %s %s hash %s groups %zu\n", pass, asset.name.c_str(), var.name.c_str(), hash.c_str(), bake.groups.size());
			}
			if (pass == 0 && legacy_rank.size() >= 2)
			{
				auto bycut = [](const std::pair<std::string, size_t>& a, const std::pair<std::string, size_t>& b) {
					if (a.second != b.second)
						return a.second < b.second;
					return a.first < b.first;
				};
				auto L = legacy_rank, M = mean_rank;
				std::sort(L.begin(), L.end(), bycut);
				std::sort(M.begin(), M.end(), bycut);
				ranking_pairs++;
				if (L.front().first != M.front().first)
					ranking_reversals++;
			}
		}
	}

	fclose(views);
	fclose(trials);
	fclose(summary);
	FILE* rk = openOut(outdir + "/ranking_mismatch.json");
	fprintf(rk, "{\"thr2_best_rank_reversals\":%d,\"assets\":%d}\n", ranking_reversals, ranking_pairs);
	fclose(rk);
	printf("baseline done ranking_reversals %d / %d\n", ranking_reversals, ranking_pairs);
	return 0;
}

static int cmdEstimator(const std::string& outdir, const std::vector<Asset>& assets)
{
	mkdirp(outdir);
	FILE* f = openOut(outdir + "/estimator.csv");
	fprintf(f, "asset,variant,thr,exact_mean_tris,exact_mean_clusters,a0,a1,a2,a2_rel_err,nesting_fail,score_ms\n");
	clodConfig cfg = clodDefaultConfig(128);
	for (const Asset& asset : assets)
	{
		LodBake bake = regroupBakeStock(asset.mesh, cfg);
		Vec3 center;
		float radius;
		meshBounds(asset.mesh.positions, center, radius);
		std::vector<Vec3> dirs;
		buildIcosahedronDirs(dirs);
		float fovy = kFovyDeg * float(M_PI) / 180.f;
		float proj = 1.f / tanf(fovy * 0.5f);
		float znear = 0.01f * radius;
		for (int thr : kThresholds)
		{
			float t = pixelThreshold(thr);
			double t0 = nowSec();
			Estimate est = estimateBake(bake, asset.mesh, t);
			double score_ms = (nowSec() - t0) * 1000.0;
			double sum_tri = 0, sum_cl = 0;
			int n = 0;
			for (int ri = 0; ri < kRadiusCount; ++ri)
			{
				float camDist = kRadii[ri] * radius;
				for (int v = 0; v < kViews; ++v)
				{
					Vec3 eye = add(center, scale(dirs[v], camDist));
					CutSel cut;
					selectCut(bake, eye.x, eye.y, eye.z, proj, znear, t, cut, false);
					sum_tri += double(cut.triangles);
					sum_cl += double(cut.clusters);
					n++;
				}
			}
			double exact = n ? sum_tri / n : 0;
			double rel = exact > 0 ? fabs(est.a2_tris - exact) / exact : fabs(est.a2_tris - exact);
			fprintf(f, "%s,stock,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.5f,%d,%.3f\n",
			    asset.name.c_str(), thr, exact, n ? sum_cl / n : 0, est.a0_tris, est.a1_tris, est.a2_tris, rel, est.nesting_fail, score_ms);
			printf("estimator %s thr %d exact %.1f A2 %.1f rel %.3f nesting_fail %d\n", asset.name.c_str(), thr, exact, est.a2_tris, rel, est.nesting_fail);
		}

		// Dense cap check: 4096 equal-area? Use 512 Fibonacci directions x radii for stock subset.
		int dense_n = 512;
		double dense_sum = 0;
		int dense_count = 0;
		float t = pixelThreshold(2);
		for (int ri = 0; ri < kRadiusCount; ++ri)
		{
			float camDist = kRadii[ri] * radius;
			for (int i = 0; i < dense_n; ++i)
			{
				double z = 1.0 - 2.0 * (i + 0.5) / dense_n;
				double rxy = sqrt(std::max(0.0, 1.0 - z * z));
				double phi = i * 2.399963229728653;
				Vec3 dir = v3(float(rxy * cos(phi)), float(rxy * sin(phi)), float(z));
				Vec3 eye = add(center, scale(dir, camDist));
				CutSel cut;
				selectCut(bake, eye.x, eye.y, eye.z, proj, znear, t, cut, false);
				dense_sum += cut.triangles;
				dense_count++;
			}
		}
		Estimate est = estimateBake(bake, asset.mesh, t);
		double dense = dense_count ? dense_sum / dense_count : 0;
		FILE* d = openOut(outdir + "/estimator_dense_" + asset.name + ".json");
		fprintf(d, "{\"asset\":\"%s\",\"thr\":2,\"dense_mean_tris\":%.3f,\"a2\":%.3f,\"rel\":%.5f,\"samples\":%d}\n",
		    asset.name.c_str(), dense, est.a2_tris, dense > 0 ? fabs(est.a2_tris - dense) / dense : 0, dense_count);
		fclose(d);
		printf("dense %s exact %.1f A2 %.1f\n", asset.name.c_str(), dense, est.a2_tris);
	}
	fclose(f);
	return 0;
}

static CutGateFloor floorFromTable(const std::map<std::string, FloorRow>& floors, const std::string& asset, int thr)
{
	CutGateFloor floor = {};
	auto it = floors.find(asset + "/stock/" + std::to_string(thr));
	if (it == floors.end())
		return floor;
	floor.present = 1;
	floor.iou = it->second.iou;
	floor.depth = it->second.depth;
	floor.normal = it->second.normal;
	return floor;
}

static CutGateResult labelSearchRows(const std::vector<ViewRow>& stock, const std::vector<ViewRow>& cand, const std::string& asset, const std::string& stock_name, const std::string& cand_name, const std::map<std::string, FloorRow>& floors)
{
	std::vector<CutGateThr> thrs;
	for (int thr : kThresholds)
	{
		std::vector<CutGateSample> samples;
		for (int v = 0; v < kViews; ++v)
		{
			const ViewRow* s = NULL;
			const ViewRow* c = NULL;
			for (const ViewRow& r : stock)
				if (r.asset == asset && r.variant == stock_name && r.view == v && r.thr_label == thr && fabsf(r.radius_mul - 2.5f) < 1e-4f)
					s = &r;
			for (const ViewRow& r : cand)
				if (r.asset == asset && r.variant == cand_name && r.view == v && r.thr_label == thr && fabsf(r.radius_mul - 2.5f) < 1e-4f)
					c = &r;
			if (!s || !c)
				continue;
			CutGateSample sample = {};
			sample.stock_iou = s->m.iou;
			sample.cand_iou = c->m.iou;
			sample.depth = c->m.depth_mae;
			sample.normal = c->m.normal_deg;
			samples.push_back(sample);
		}
		thrs.push_back(cutGateSummarizeThr(thr, floorFromTable(floors, asset, thr), samples));
	}
	return cutGateLabel(true, "", thrs, 0.005, 0.030);
}

static double qualityLoss(const std::vector<ViewRow>& stock, const std::vector<ViewRow>& cand, const std::string& asset)
{
	double s = 0, c = 0;
	int n = 0;
	for (size_t i = 0; i < stock.size(); ++i)
	{
		if (stock[i].asset != asset || fabsf(stock[i].radius_mul - 2.5f) > 1e-4f)
			continue;
		s += stock[i].m.iou;
		n++;
	}
	for (size_t i = 0; i < cand.size(); ++i)
	{
		if (cand[i].asset != asset || fabsf(cand[i].radius_mul - 2.5f) > 1e-4f)
			continue;
		c += cand[i].m.iou;
	}
	if (!n)
		return 0;
	return s / n - c / n;
}

static int cmdSearch(const std::string& outdir, const std::vector<Asset>& assets, int budget)
{
	mkdirp(outdir);
	FILE* trials = openOut(outdir + "/search_trials.jsonl");
	FILE* views = openOut(outdir + "/search_views.csv");
	fprintf(views, "asset,variant,mode,pass,view,radius_mul,thr,threshold,fovy,viewport,iou,depth_mae,normal_deg,cut_tris,cut_clusters,cut_vertices,empty,cut_hash\n");

	std::map<std::string, FloorRow> floors;
	loadFloors("research/experiments/clod-cut-20261225/captured/floors.json", floors);

	for (const Asset& asset : assets)
	{
		clodConfig stock_cfg = clodDefaultConfig(128);
		LodBake stock = regroupBakeStock(asset.mesh, stock_cfg);
		Variant stock_var;
		stock_var.name = "stock";
		stock_var.arm = "B0";
		stock_var.mode_name = "stock";
		stock_var.mode = 0;
		stock_var.config = stock_cfg;
		std::vector<ViewRow> stock_rows;
		evalViews(asset, stock_var, stock, 0, false, true, stock_rows);
		writeViews(views, stock_rows);

		LodBake depth0;
		std::string err;
		regroupCaptureDepth0(asset.mesh, stock_cfg, &depth0, &err);
		std::vector<LegalMove> moves = regroupEnumerateMoves(asset.mesh, stock_cfg, depth0);
		printf("%s legal moves %zu depth0 groups %d\n", asset.name.c_str(), moves.size(), depth0.depth0_group_count);

		Estimate stock_est = estimateBake(stock, asset.mesh, pixelThreshold(2));

		auto logTrial = [&](const std::string& arm, int seed, int iter, const std::string& key, const std::string& disp, const LodBake* bake, double iou_loss, double a2, int q0, double seconds) {
			fprintf(trials,
			    "{\"asset\":\"%s\",\"arm\":\"%s\",\"seed\":%d,\"iter\":%d,\"edit\":\"%s\",\"disposition\":\"%s\",\"hash\":\"%s\",\"iou_loss\":%.6f,\"a2\":%.3f,\"q0\":%d,\"seconds\":%.3f}\n",
			    asset.name.c_str(), arm.c_str(), seed, iter, key.c_str(), disp.c_str(), bake ? regroupBakeHash(*bake).c_str() : "", iou_loss, a2, q0, seconds);
			fflush(trials);
		};

		// B1 incumbent
		{
			Variant v = stock_var;
			v.name = "incumbent";
			v.arm = "B1";
			v.config = incumbentConfig();
			double t0 = nowSec();
			LodBake bake = regroupBakeStock(asset.mesh, v.config);
			std::vector<ViewRow> rows;
			evalViews(asset, v, bake, 0, false, true, rows);
			writeViews(views, rows);
			double loss = qualityLoss(stock_rows, rows, asset.name);
			Estimate est = estimateBake(bake, asset.mesh, pixelThreshold(2));
			CutGateResult gate = labelSearchRows(stock_rows, rows, asset.name, stock_var.name, v.name, floors);
			logTrial("B1", 0, 0, "incumbent", gate.disposition, &bake, loss, est.a2_tris, gate.q0, nowSec() - t0);
		}

		// B2 tiny global sweep
		const int psizes[] = {8, 16, 24};
		const float ratios[] = {0.4f, 0.5f, 0.6f};
		int b2 = 0;
		for (int ps : psizes)
			for (float ratio : ratios)
			{
				if (ps == 16 && fabsf(ratio - 0.5f) < 1e-6f)
					continue;
				if (b2 >= budget)
					break;
				Variant v = stock_var;
				v.arm = "B2";
				v.config.partition_size = size_t(ps);
				v.config.simplify_ratio = ratio;
				char name[64];
				snprintf(name, sizeof(name), "b2_p%d_r%.1f", ps, ratio);
				v.name = name;
				double t0 = nowSec();
				LodBake bake = regroupBakeStock(asset.mesh, v.config);
				std::vector<ViewRow> rows;
				evalViews(asset, v, bake, 0, false, true, rows);
				writeViews(views, rows);
				double loss = qualityLoss(stock_rows, rows, asset.name);
				Estimate est = estimateBake(bake, asset.mesh, pixelThreshold(2));
				CutGateResult gate = labelSearchRows(stock_rows, rows, asset.name, stock_var.name, v.name, floors);
				logTrial("B2", 0, b2, name, gate.disposition, &bake, loss, est.a2_tris, gate.q0, nowSec() - t0);
				b2++;
			}

		auto runLocal = [&](const char* arm, int seed, bool random_policy, bool lock_policy, bool cut_policy) {
			std::mt19937 rng(uint32_t(seed) + 17u);
			std::vector<char> used(moves.size(), 0);
			std::vector<size_t> order(moves.size());
			for (size_t i = 0; i < order.size(); ++i)
				order[i] = i;
			if (random_policy)
				std::shuffle(order.begin(), order.end(), rng);
			else if (lock_policy)
				std::sort(order.begin(), order.end(), [&](size_t i, size_t j) {
					if (moves[i].lock_delta != moves[j].lock_delta)
						return moves[i].lock_delta < moves[j].lock_delta;
					if (moves[i].shared_edges != moves[j].shared_edges)
						return moves[i].shared_edges > moves[j].shared_edges;
					return moves[i].key < moves[j].key;
				});
			else if (cut_policy)
				std::sort(order.begin(), order.end(), [&](size_t i, size_t j) {
					// Prefer high shared-edge boundary moves first; activation ranking happens after bake.
					if (moves[i].shared_edges != moves[j].shared_edges)
						return moves[i].shared_edges > moves[j].shared_edges;
					return moves[i].key < moves[j].key;
				});

			int done = 0;
			for (size_t oi = 0; oi < order.size() && done < budget; ++oi)
			{
				const LegalMove& mv = moves[order[oi]];
				double t0 = nowSec();
				std::string why;
				LodBake bake = regroupBakeEdited(asset.mesh, stock_cfg, std::vector<RegroupEdit>(1, mv.edit), &why);
				if (bake.groups.empty())
				{
					logTrial(arm, seed, done, mv.key, why.empty() ? "invalid" : why, NULL, 0, 0, 0, nowSec() - t0);
					done++;
					continue;
				}
				if (regroupBakeHash(bake) == regroupBakeHash(stock))
				{
					logTrial(arm, seed, done, mv.key, "duplicate", &bake, 0, stock_est.a2_tris, 1, nowSec() - t0);
					done++;
					continue;
				}
				Variant v = stock_var;
				v.name = std::string(arm) + "_" + mv.key;
				v.arm = arm;
				v.edits.push_back(mv.edit);
				std::vector<ViewRow> rows;
				evalViews(asset, v, bake, 0, false, true, rows);
				writeViews(views, rows);
				double loss = qualityLoss(stock_rows, rows, asset.name);
				Estimate est = estimateBake(bake, asset.mesh, pixelThreshold(2));
				CutGateResult gate = labelSearchRows(stock_rows, rows, asset.name, stock_var.name, v.name, floors);
				std::string disp = gate.disposition;
				if (gate.q0 && est.a2_tris + 1e-6 < stock_est.a2_tris)
					disp = "q0_cheaper";
				logTrial(arm, seed, done, mv.key, disp, &bake, loss, est.a2_tris, gate.q0, nowSec() - t0);
				printf("%s %s %s a2 %.1f loss %.4f q0 %d %s\n", asset.name.c_str(), arm, mv.key.c_str(), est.a2_tris, loss, gate.q0, disp.c_str());
				done++;
			}
			if (moves.empty())
				logTrial(arm, seed, 0, "", "exhausted", NULL, 0, 0, 0, 0);
		};

		runLocal("B3", 1, true, false, false);
		runLocal("B3", 2, true, false, false);
		runLocal("B3", 3, true, false, false);
		runLocal("B4", 0, false, true, false);
		runLocal("B5", 0, false, false, true);
	}

	fclose(trials);
	fclose(views);
	return 0;
}

static int cmdMoves(const std::string& outdir, const std::vector<Asset>& assets)
{
	mkdirp(outdir);
	FILE* f = openOut(outdir + "/legal_moves.jsonl");
	clodConfig cfg = clodDefaultConfig(128);
	for (const Asset& asset : assets)
	{
		LodBake depth0;
		std::string err;
		regroupCaptureDepth0(asset.mesh, cfg, &depth0, &err);
		std::vector<LegalMove> moves = regroupEnumerateMoves(asset.mesh, cfg, depth0);
		int swaps = 0, xfers = 0;
		for (const LegalMove& m : moves)
		{
			if (m.edit.kind == RegroupSwap)
				swaps++;
			else
				xfers++;
		}
		fprintf(f, "{\"asset\":\"%s\",\"depth0_groups\":%d,\"depth0_clusters\":%zu,\"legal_moves\":%zu,\"swaps\":%d,\"transfers\":%d}\n",
		    asset.name.c_str(), depth0.depth0_group_count, depth0.depth0_ids.size(), moves.size(), swaps, xfers);
		printf("%s legal moves %zu swaps %d transfers %d clusters %zu groups %d\n",
		    asset.name.c_str(), moves.size(), swaps, xfers, depth0.depth0_ids.size(), depth0.depth0_group_count);
	}
	fclose(f);
	return 0;
}

static int cmdConfirm(const std::string& outdir, const Asset& asset, int partition_size, float ratio, const char* edit_key)
{
	mkdirp(outdir);
	clodConfig cfg = clodDefaultConfig(128);
	Variant stock;
	stock.name = "stock";
	stock.arm = "B0";
	stock.mode_name = "stock";
	stock.mode = 0;
	stock.config = cfg;
	LodBake stock_bake = regroupBakeStock(asset.mesh, cfg);
	std::vector<ViewRow> stock_rows;
	evalViews(asset, stock, stock_bake, 0, true, true, stock_rows);

	Variant cand = stock;
	LodBake bake;
	std::string err;
	if (edit_key && edit_key[0])
	{
		LodBake depth0;
		regroupCaptureDepth0(asset.mesh, cfg, &depth0, &err);
		std::vector<LegalMove> moves = regroupEnumerateMoves(asset.mesh, cfg, depth0);
		const LegalMove* found = NULL;
		for (const LegalMove& m : moves)
			if (m.key == edit_key)
				found = &m;
		if (!found)
		{
			fprintf(stderr, "edit not found: %s\n", edit_key);
			return 1;
		}
		cand.edits.push_back(found->edit);
		cand.name = std::string("confirm_") + edit_key;
		bake = regroupBakeEdited(asset.mesh, cfg, cand.edits, &err);
	}
	else
	{
		cfg.partition_size = size_t(partition_size);
		cfg.simplify_ratio = ratio;
		cand.config = cfg;
		char name[64];
		snprintf(name, sizeof(name), "confirm_p%d_r%.1f", partition_size, ratio);
		cand.name = name;
		bake = regroupBakeStock(asset.mesh, cfg);
	}
	if (bake.groups.empty())
	{
		fprintf(stderr, "confirm bake failed: %s\n", err.c_str());
		return 1;
	}
	std::vector<ViewRow> rows;
	evalViews(asset, cand, bake, 0, true, true, rows);
	FILE* f = openOut(outdir + "/confirm_views.csv");
	fprintf(f, "asset,variant,mode,pass,view,radius_mul,thr,threshold,fovy,viewport,iou,depth_mae,normal_deg,cut_tris,cut_clusters,cut_vertices,empty,cut_hash\n");
	writeViews(f, stock_rows);
	writeViews(f, rows);
	fclose(f);

	FILE* s = openOut(outdir + "/confirm_" + asset.name + ".json");
	fprintf(s, "{\"asset\":\"%s\",\"candidate\":\"%s\",\"hash\":\"%s\",\"stock_hash\":\"%s\"",
	    asset.name.c_str(), cand.name.c_str(), regroupBakeHash(bake).c_str(), regroupBakeHash(stock_bake).c_str());
	for (int ri = 0; ri < kRadiusCount; ++ri)
	{
		for (int thr : kThresholds)
		{
			auto mean_cut = [&](const std::vector<ViewRow>& rs, const std::string& variant) {
				double sum = 0;
				int n = 0;
				for (const ViewRow& r : rs)
					if (r.variant == variant && r.thr_label == thr && fabsf(r.radius_mul - kRadii[ri]) < 1e-4f)
					{
						sum += double(r.m.cut_tris);
						n++;
					}
				return n ? sum / n : 0.0;
			};
			fprintf(s, ",\"R%.1f_thr%d_stock\":%.3f,\"R%.1f_thr%d_cand\":%.3f",
			    kRadii[ri], thr, mean_cut(stock_rows, "stock"), kRadii[ri], thr, mean_cut(rows, cand.name));
		}
	}
	fprintf(s, "}\n");
	fclose(s);
	printf("confirm %s %s hash %s\n", asset.name.c_str(), cand.name.c_str(), regroupBakeHash(bake).c_str());
	return 0;
}

static void usage()
{
	fprintf(stderr, "usage: clusterlod_cut_study --self-test|--baseline|--estimator|--search|--moves|--confirm [--out dir] [--budget N] [--partition N] [--ratio R] [--edit key] [--obj path]...\n");
}

int main(int argc, char** argv)
{
	std::string mode, outdir = "research/experiments/clod-cut-20261225";
	int budget = 8;
	int partition_size = 16;
	float ratio = 0.5f;
	const char* edit_key = "";
	std::vector<std::string> objs;
	for (int i = 1; i < argc; ++i)
	{
		if (strcmp(argv[i], "--self-test") == 0)
			mode = "self-test";
		else if (strcmp(argv[i], "--baseline") == 0)
			mode = "baseline";
		else if (strcmp(argv[i], "--estimator") == 0)
			mode = "estimator";
		else if (strcmp(argv[i], "--search") == 0)
			mode = "search";
		else if (strcmp(argv[i], "--moves") == 0)
			mode = "moves";
		else if (strcmp(argv[i], "--confirm") == 0)
			mode = "confirm";
		else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc)
			outdir = argv[++i];
		else if (strcmp(argv[i], "--budget") == 0 && i + 1 < argc)
			budget = atoi(argv[++i]);
		else if (strcmp(argv[i], "--partition") == 0 && i + 1 < argc)
			partition_size = atoi(argv[++i]);
		else if (strcmp(argv[i], "--ratio") == 0 && i + 1 < argc)
			ratio = float(atof(argv[++i]));
		else if (strcmp(argv[i], "--edit") == 0 && i + 1 < argc)
			edit_key = argv[++i];
		else if (strcmp(argv[i], "--obj") == 0 && i + 1 < argc)
			objs.push_back(argv[++i]);
		else
		{
			usage();
			return 1;
		}
	}
	if (mode.empty())
	{
		usage();
		return 1;
	}
	mkdirp(outdir);
	if (mode == "self-test")
		return cmdSelfTest(outdir);

	std::vector<Asset> assets;
	if (objs.empty())
	{
		objs.push_back("research/meshes/teapot.obj");
		objs.push_back("research/meshes/bunny.obj");
		objs.push_back("research/meshes/spot.obj");
	}
	for (const std::string& path : objs)
	{
		Asset a;
		a.path = path;
		a.name = path;
		size_t slash = path.find_last_of('/');
		if (slash != std::string::npos)
			a.name = path.substr(slash + 1);
		if (a.name.size() > 4 && a.name.substr(a.name.size() - 4) == ".obj")
			a.name = a.name.substr(0, a.name.size() - 4);
		if (!loadObj(path.c_str(), a.mesh))
		{
			fprintf(stderr, "failed to load %s\n", path.c_str());
			return 1;
		}
		assets.push_back(a);
	}

	if (mode == "baseline")
		return cmdBaseline(outdir, assets);
	if (mode == "estimator")
		return cmdEstimator(outdir, assets);
	if (mode == "search")
		return cmdSearch(outdir, assets, budget);
	if (mode == "moves")
		return cmdMoves(outdir, assets);
	if (mode == "confirm")
	{
		if (assets.size() != 1)
		{
			fprintf(stderr, "--confirm needs exactly one --obj\n");
			return 1;
		}
		return cmdConfirm(outdir, assets[0], partition_size, ratio, edit_key);
	}
	usage();
	return 1;
}
