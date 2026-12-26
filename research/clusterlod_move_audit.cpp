// Exhaustive depth-0 move audit: score before bake, official gates, 144-view rows.
// Research-only. Does not change stock clodDefaultConfig or the frozen evaluator.
#define _USE_MATH_DEFINES
#include "meshoptimizer.h"
#include "clusterlod.h"
#include "clusterlod_cut_gate.h"
#include "clusterlod_regroup.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <map>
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
static const int kOfficialRadius = 1;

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
	std::string asset, bake_hash, move_key;
	int view, thr_label;
	float radius_mul, threshold;
	Metrics m;
	std::string cut_hash;
};

struct Asset
{
	std::string name, path;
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

struct CutSel
{
	std::vector<unsigned int> indices;
	std::vector<int> cluster_ids;
	size_t triangles, clusters, vertices;
	std::string hash;
};

static void selectCut(const LodBake& bake, float cx, float cy, float cz, float proj, float znear, float threshold, CutSel& cut, bool count_vertices)
{
	cut.indices.clear();
	cut.cluster_ids.clear();
	cut.triangles = cut.clusters = cut.vertices = 0;
	unsigned long long h = 1469598103934665603ull;
	int cid = 0;
	for (size_t g = 0; g < bake.groups.size(); ++g)
	{
		const LodGroup& group = bake.groups[g];
		for (size_t c = 0; c < group.clusters.size(); ++c, ++cid)
		{
			const LodCluster& cluster = group.clusters[c];
			bool refinedOk = cluster.refined < 0 || boundsErrorF(bake.groups[size_t(cluster.refined)].simplified, cx, cy, cz, proj, znear) <= threshold;
			bool groupOver = boundsErrorF(group.simplified, cx, cy, cz, proj, znear) > threshold;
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
	if (count_vertices)
	{
		std::map<unsigned int, char> uniq;
		for (size_t i = 0; i < cut.indices.size(); ++i)
			uniq[cut.indices[i]] = 1;
		cut.vertices = uniq.size();
	}
	char buf[32];
	snprintf(buf, sizeof(buf), "%016llx", h);
	cut.hash = buf;
}

static size_t countCutTriangles(const LodBake& bake, float cx, float cy, float cz, float proj, float znear, float threshold)
{
	size_t triangles = 0;
	for (size_t g = 0; g < bake.groups.size(); ++g)
	{
		const LodGroup& group = bake.groups[g];
		for (size_t c = 0; c < group.clusters.size(); ++c)
		{
			const LodCluster& cluster = group.clusters[c];
			bool refinedOk = cluster.refined < 0 || boundsErrorF(bake.groups[size_t(cluster.refined)].simplified, cx, cy, cz, proj, znear) <= threshold;
			bool groupOver = boundsErrorF(group.simplified, cx, cy, cz, proj, znear) > threshold;
			if (refinedOk && groupOver)
				triangles += cluster.indices.size() / 3;
		}
	}
	return triangles;
}

static void assembleSnapshots(const LodBake& bake, const std::vector<float>& original, const CutSel& cut, std::vector<float>& positions)
{
	positions = original;
	size_t sel = 0;
	int cid = 0;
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

struct FloorTable
{
	std::map<std::string, CutGateFloor> rows;
};

static bool loadFloors(const char* path, FloorTable& floors)
{
	FILE* f = fopen(path, "rb");
	if (!f)
		return false;
	std::string json;
	char buf[4096];
	while (size_t n = fread(buf, 1, sizeof(buf), f))
		json.append(buf, n);
	fclose(f);
	const char* meshes[] = {"spot", "teapot", "bunny", "dragon"};
	const char* thrs[] = {"1", "2", "4"};
	for (const char* mesh : meshes)
	{
		std::string mkey = std::string("\"") + mesh + "\"";
		size_t mp = json.find(mkey);
		if (mp == std::string::npos)
			continue;
		size_t sp = json.find("\"stock\"", mp);
		if (sp == std::string::npos)
			continue;
		for (const char* thr : thrs)
		{
			std::string tkey = std::string("\"") + thr + "\"";
			size_t tp = json.find(tkey, sp);
			if (tp == std::string::npos)
				continue;
			CutGateFloor row = {};
			const char* s = json.c_str() + tp;
			const char* iou = strstr(s, "\"iou\"");
			const char* dep = strstr(s, "\"depth_mae\"");
			const char* nor = strstr(s, "\"normal_deg\"");
			if (iou && dep && nor)
			{
				row.present = 1;
				row.iou = atof(iou + 6);
				row.depth = atof(dep + 12);
				row.normal = atof(nor + 13);
			}
			floors.rows[std::string(mesh) + "/stock/" + thr] = row;
		}
	}
	return !floors.rows.empty();
}

static CutGateFloor floorFor(const FloorTable& floors, const std::string& asset, int thr)
{
	auto it = floors.rows.find(asset + "/stock/" + std::to_string(thr));
	if (it == floors.rows.end())
		return {};
	return it->second;
}

struct RefCache
{
	Vec3 center;
	float radius;
	float proj;
	float znear;
	std::vector<Vec3> dirs;
	std::map<std::pair<int, int>, Frame> refs;
};

static void buildRefs(const Asset& asset, RefCache& cache)
{
	meshBounds(asset.mesh.positions, cache.center, cache.radius);
	buildIcosahedronDirs(cache.dirs);
	float fovy = kFovyDeg * float(M_PI) / 180.f;
	cache.proj = 1.f / tanf(fovy * 0.5f);
	cache.znear = 0.01f * cache.radius;
	for (int ri = 0; ri < kRadiusCount; ++ri)
	{
		float camDist = kRadii[ri] * cache.radius;
		for (int v = 0; v < kViews; ++v)
		{
			Vec3 eye = add(cache.center, scale(cache.dirs[v], camDist));
			Frame ref;
			rasterizeMesh(asset.mesh.positions, asset.mesh.indices, eye, cache.center, cache.radius, ref);
			cache.refs[std::make_pair(ri, v)] = ref;
		}
	}
}

static void evalBake(const Asset& asset, const LodBake& bake, const std::string& bake_hash, const std::string& move_key, const RefCache& cache, std::vector<ViewRow>& rows)
{
	for (int ti = 0; ti < 3; ++ti)
	{
		int thr = kThresholds[ti];
		float t = pixelThreshold(thr);
		for (int ri = 0; ri < kRadiusCount; ++ri)
		{
			float camDist = kRadii[ri] * cache.radius;
			for (int v = 0; v < kViews; ++v)
			{
				Vec3 eye = add(cache.center, scale(cache.dirs[v], camDist));
				CutSel cut;
				selectCut(bake, eye.x, eye.y, eye.z, cache.proj, cache.znear, t, cut, true);
				ViewRow row = {};
				row.asset = asset.name;
				row.bake_hash = bake_hash;
				row.move_key = move_key;
				row.view = v;
				row.thr_label = thr;
				row.radius_mul = kRadii[ri];
				row.threshold = t;
				row.cut_hash = cut.hash;
				row.m.cut_tris = cut.triangles;
				row.m.cut_clusters = cut.clusters;
				row.m.cut_vertices = cut.vertices;
				row.m.empty = cut.indices.empty() ? 1 : 0;
				std::vector<float> pos;
				assembleSnapshots(bake, asset.mesh.positions, cut, pos);
				Frame cutFrame;
				if (!cut.indices.empty())
					rasterizeMesh(pos, cut.indices, eye, cache.center, cache.radius, cutFrame);
				Metrics m = compareFrames(cache.refs.find(std::make_pair(ri, v))->second, cutFrame);
				row.m.iou = m.iou;
				row.m.depth_mae = m.depth_mae;
				row.m.normal_deg = m.normal_deg;
				rows.push_back(row);
			}
		}
	}
}

static void writeViewHeader(FILE* f)
{
	fprintf(f, "asset,bake_hash,move_key,view,radius_mul,thr,threshold,iou,depth_mae,normal_deg,cut_tris,cut_clusters,cut_vertices,empty,cut_hash\n");
}

static void writeViews(FILE* f, const std::vector<ViewRow>& rows)
{
	for (const ViewRow& r : rows)
	{
		fprintf(f, "%s,%s,%s,%d,%.3f,%d,%.6f,%.8f,%.8f,%.6f,%zu,%zu,%zu,%d,%s\n",
		    r.asset.c_str(), r.bake_hash.c_str(), r.move_key.c_str(), r.view, r.radius_mul, r.thr_label, r.threshold,
		    r.m.iou, r.m.depth_mae, r.m.normal_deg, r.m.cut_tris, r.m.cut_clusters, r.m.cut_vertices, r.m.empty, r.cut_hash.c_str());
	}
}

static const ViewRow* findView(const std::vector<ViewRow>& rows, int view, float radius, int thr)
{
	for (const ViewRow& r : rows)
		if (r.view == view && r.thr_label == thr && fabsf(r.radius_mul - radius) < 1e-4f)
			return &r;
	return NULL;
}

static double meanTris(const std::vector<ViewRow>& rows, bool official_only)
{
	double sum = 0;
	int n = 0;
	for (const ViewRow& r : rows)
	{
		if (official_only && fabsf(r.radius_mul - 2.5f) > 1e-4f)
			continue;
		sum += double(r.m.cut_tris);
		n++;
	}
	return n ? sum / n : 0.0;
}

struct HardDiag
{
	int dag_ok;
	int stuck_ok;
	int seams_ok;
	int seams_applicable;
	int hausdorff_applicable;
	int stuck_groups;
	double stuck_rate;
	std::string reason;
};

static HardDiag diagnoseHard(const LodBake& bake, const LodBake& stock, const MeshInput& mesh)
{
	HardDiag d = {};
	d.seams_applicable = bake.snapshots.empty() ? 0 : 1;
	d.hausdorff_applicable = 0;
	std::vector<QualityGateClusterView> cluster_store;
	std::vector<QualityGateGroupView> views(bake.groups.size());
	std::vector<float> errors(bake.groups.size());
	size_t cluster_total = 0;
	for (const LodGroup& g : bake.groups)
		cluster_total += g.clusters.size();
	cluster_store.resize(cluster_total);
	size_t cursor = 0;
	for (size_t g = 0; g < bake.groups.size(); ++g)
	{
		errors[g] = bake.groups[g].simplified.error;
		views[g].depth = bake.groups[g].depth;
		views[g].error = bake.groups[g].simplified.error;
		views[g].snapshot = bake.groups[g].snapshot;
		views[g].cluster_count = bake.groups[g].clusters.size();
		views[g].clusters = bake.groups[g].clusters.empty() ? NULL : &cluster_store[cursor];
		for (size_t c = 0; c < bake.groups[g].clusters.size(); ++c, ++cursor)
		{
			cluster_store[cursor].refined = bake.groups[g].clusters[c].refined;
			cluster_store[cursor].indices = bake.groups[g].clusters[c].indices.data();
			cluster_store[cursor].index_count = bake.groups[g].clusters[c].indices.size();
		}
	}
	std::string reason;
	d.dag_ok = qualityGateDagOk(views.data(), views.size(), &reason) ? 1 : 0;
	if (!d.dag_ok)
		d.reason = reason;
	std::vector<float> stock_err(stock.groups.size());
	for (size_t i = 0; i < stock.groups.size(); ++i)
		stock_err[i] = stock.groups[i].simplified.error;
	QualityGateStuckStats cand = qualityGateStuckStats(errors.data(), errors.size());
	QualityGateStuckStats base = qualityGateStuckStats(stock_err.data(), stock_err.size());
	d.stuck_groups = cand.stuck_groups;
	d.stuck_rate = cand.stuck_rate;
	d.stuck_ok = qualityGateStuckRejects(cand, base, &reason) ? 0 : 1;
	if (!d.stuck_ok && d.reason.empty())
		d.reason = reason;
	if (d.seams_applicable)
	{
		d.seams_ok = qualityGateSeamsUnmoved(views.data(), views.size(), mesh.positions.size() / 3, bake.snapshots, mesh.positions.data(), &reason) ? 1 : 0;
		if (!d.seams_ok && d.reason.empty())
			d.reason = reason;
	}
	else
		d.seams_ok = 1;
	return d;
}

static CutGateResult labelBake(const std::string& asset, const FloorTable& floors, const std::vector<ViewRow>& stock_rows, const std::vector<ViewRow>& cand_rows, const HardDiag& hard)
{
	std::vector<CutGateThr> thrs;
	for (int thr : kThresholds)
	{
		std::vector<CutGateSample> samples;
		for (int v = 0; v < kViews; ++v)
		{
			const ViewRow* s = findView(stock_rows, v, 2.5f, thr);
			const ViewRow* c = findView(cand_rows, v, 2.5f, thr);
			if (!s || !c)
				continue;
			CutGateSample sample = {};
			sample.stock_iou = s->m.iou;
			sample.cand_iou = c->m.iou;
			sample.depth = c->m.depth_mae;
			sample.normal = c->m.normal_deg;
			samples.push_back(sample);
		}
		thrs.push_back(cutGateSummarizeThr(thr, floorFor(floors, asset, thr), samples));
	}
	bool hard_valid = hard.dag_ok && hard.stuck_ok && hard.seams_ok;
	return cutGateLabel(hard_valid, hard.reason, thrs, 0.005, 0.030);
}

static clodBounds dryBounds(const Depth0GroupDry& g)
{
	clodBounds b = {};
	b.center[0] = g.center[0];
	b.center[1] = g.center[1];
	b.center[2] = g.center[2];
	b.radius = g.radius;
	b.error = g.error;
	return b;
}

static double patchWork(const Depth0DryResult& dry, const std::vector<int>& groups, const RefCache& cache)
{
	double sum = 0;
	int n = 0;
	for (int ti = 0; ti < 3; ++ti)
	{
		float t = pixelThreshold(kThresholds[ti]);
		for (int ri = 0; ri < kRadiusCount; ++ri)
		{
			float camDist = kRadii[ri] * cache.radius;
			for (int v = 0; v < kViews; ++v)
			{
				Vec3 eye = add(cache.center, scale(cache.dirs[v], camDist));
				for (int g : groups)
				{
					const Depth0GroupDry& row = dry.groups[size_t(g)];
					double p = boundsErrorF(dryBounds(row), eye.x, eye.y, eye.z, cache.proj, cache.znear) > t ? 1.0 : 0.0;
					double drawn = row.terminal ? double(row.input_tris) : (p * double(row.input_tris) + (1.0 - p) * double(row.output_tris));
					sum += drawn;
				}
				n++;
			}
		}
	}
	return n ? sum / n : 0.0;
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
	e.L = h <= znear ? -1.0 : double(b.radius) + h;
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

struct EstimateCost
{
	double prep_ms, a2_ms, exact_ms;
	double a2_tris, exact_tris;
	int nesting_fail;
	int unique_ready;
};

static EstimateCost estimateIsolated(const LodBake& bake, float tau, const RefCache& cache)
{
	EstimateCost out = {};
	double t0 = nowSec();
	std::vector<size_t> unique_verts;
	unique_verts.reserve(256);
	for (size_t g = 0; g < bake.groups.size(); ++g)
		for (size_t c = 0; c < bake.groups[g].clusters.size(); ++c)
		{
			std::map<unsigned int, char> uniq;
			for (unsigned int idx : bake.groups[g].clusters[c].indices)
				uniq[idx] = 1;
			unique_verts.push_back(uniq.size());
		}
	out.unique_ready = 1;
	out.prep_ms = (nowSec() - t0) * 1000.0;

	float fovy = kFovyDeg * float(M_PI) / 180.f;
	double proj = 1.0 / tan(double(fovy) * 0.5);
	double k = proj * 0.5;
	std::vector<GroupEvent> events(bake.groups.size());
	for (size_t g = 0; g < bake.groups.size(); ++g)
		events[g] = makeEvent(bake.groups[g].simplified, cache.center, k, tau, cache.znear);

	t0 = nowSec();
	double a2_sum = 0;
	int nesting_fail = 0;
	for (int ri = 0; ri < kRadiusCount; ++ri)
	{
		double d = double(kRadii[ri]) * double(cache.radius);
		std::vector<double> Pg(bake.groups.size(), 0.0);
		for (size_t g = 0; g < bake.groups.size(); ++g)
			Pg[g] = capFraction(d, events[g].s, events[g].L);
		double tri = 0;
		for (size_t g = 0; g < bake.groups.size(); ++g)
		{
			for (size_t c = 0; c < bake.groups[g].clusters.size(); ++c)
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
						double hits = 0;
						int samples = 0;
						float camDist = kRadii[ri] * cache.radius;
						for (int v = 0; v < kViews; ++v)
						{
							Vec3 eye = add(cache.center, scale(cache.dirs[v], camDist));
							bool refinedOk = boundsErrorF(bake.groups[size_t(cl.refined)].simplified, eye.x, eye.y, eye.z, cache.proj, cache.znear) <= tau;
							bool groupOver = boundsErrorF(bake.groups[g].simplified, eye.x, eye.y, eye.z, cache.proj, cache.znear) > tau;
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
				tri += Pc * (cl.indices.size() / 3.0);
			}
		}
		a2_sum += tri;
	}
	out.a2_tris = a2_sum / double(kRadiusCount);
	out.nesting_fail = nesting_fail;
	out.a2_ms = (nowSec() - t0) * 1000.0;

	t0 = nowSec();
	double exact = 0;
	int n = 0;
	for (int ri = 0; ri < kRadiusCount; ++ri)
	{
		float camDist = kRadii[ri] * cache.radius;
		for (int v = 0; v < kViews; ++v)
		{
			Vec3 eye = add(cache.center, scale(cache.dirs[v], camDist));
			exact += double(countCutTriangles(bake, eye.x, eye.y, eye.z, cache.proj, cache.znear, tau));
			n++;
		}
	}
	out.exact_tris = n ? exact / n : 0.0;
	out.exact_ms = (nowSec() - t0) * 1000.0;
	(void)unique_verts;
	return out;
}

static int expectedMoves(const std::string& name)
{
	if (name == "teapot")
		return 17;
	if (name == "bunny")
		return 203;
	if (name == "spot")
		return 50;
	return -1;
}

static int gateSelfTest()
{
	CutGateFloor floor = {};
	floor.present = 1;
	floor.iou = 0.9990;
	floor.depth = 0.0010;
	floor.normal = 1.0000;
	std::vector<CutGateSample> ok(12);
	for (CutGateSample& s : ok)
	{
		s.stock_iou = 0.9990;
		s.cand_iou = 0.9990;
		s.depth = 0.0010;
		s.normal = 1.0000;
	}
	CutGateThr pass = cutGateSummarizeThr(2, floor, ok);
	CutGateResult q0 = cutGateLabel(true, "", std::vector<CutGateThr>(1, pass), 0.005, 0.030);
	if (q0.disposition != "q0")
	{
		fprintf(stderr, "gate self-test: expected q0, got %s\n", q0.disposition.c_str());
		return 1;
	}

	CutGateFloor missing = {};
	CutGateThr unscored_thr = cutGateSummarizeThr(2, missing, ok);
	CutGateResult unscored = cutGateLabel(true, "", std::vector<CutGateThr>(1, unscored_thr), 0.005, 0.030);
	if (unscored.disposition != "unscored" || !unscored.unscored)
	{
		fprintf(stderr, "gate self-test: missing floor must be unscored\n");
		return 1;
	}

	std::vector<CutGateSample> tail = ok;
	tail[0].cand_iou = 0.9990 - 0.025; // worst > 4*0.005
	CutGateThr tail_thr = cutGateSummarizeThr(2, floor, tail);
	CutGateResult tail_gate = cutGateLabel(true, "", std::vector<CutGateThr>(1, tail_thr), 0.005, 0.030);
	if (tail_gate.disposition == "q1" || tail_gate.q1_1x)
	{
		fprintf(stderr, "gate self-test: one failed tail must not be Q1, got %s\n", tail_gate.disposition.c_str());
		return 1;
	}

	std::vector<CutGateSample> normal_miss = ok;
	for (CutGateSample& s : normal_miss)
	{
		s.cand_iou = 0.9980;
		s.normal = 1.0100; // above floor + 1e-3
	}
	CutGateThr normal_thr = cutGateSummarizeThr(2, floor, normal_miss);
	CutGateResult normal_gate = cutGateLabel(true, "", std::vector<CutGateThr>(1, normal_thr), 0.005, 0.030);
	if (normal_gate.disposition == "q1" || normal_gate.q1_1x || normal_gate.q0)
	{
		fprintf(stderr, "gate self-test: normal-only miss must not be Q0 or Q1, got %s\n", normal_gate.disposition.c_str());
		return 1;
	}
	if (normal_gate.q1_1x || normal_gate.q0)
	{
		fprintf(stderr, "gate self-test: normal-only miss must stay outside default Q1, got %s\n", normal_gate.disposition.c_str());
		return 1;
	}
	return 0;
}

static int cmdSelfTest(const std::vector<Asset>& assets)
{
	if (gateSelfTest() != 0)
		return 1;
	clodConfig cfg = clodDefaultConfig(128);
	for (const Asset& asset : assets)
	{
		LodBake stock = regroupBakeStock(asset.mesh, cfg);
		LodBake depth0;
		std::string err;
		if (!regroupCaptureDepth0(asset.mesh, cfg, &depth0, &err))
		{
			fprintf(stderr, "self-test: capture failed for %s\n", asset.name.c_str());
			return 1;
		}
		std::string noop_err;
		LodBake noop = regroupBakeEdited(asset.mesh, cfg, {}, &noop_err);
		if (regroupBakeHash(stock) != regroupBakeHash(noop))
		{
			fprintf(stderr, "self-test: empty edit hash mismatch on %s\n", asset.name.c_str());
			return 1;
		}
		std::vector<LegalMove> moves = regroupEnumerateMoves(asset.mesh, cfg, depth0);
		int expect = expectedMoves(asset.name);
		if (expect >= 0 && int(moves.size()) != expect)
		{
			fprintf(stderr, "self-test: %s legal moves %zu, expected %d\n", asset.name.c_str(), moves.size(), expect);
			return 1;
		}
		Depth0DryResult dry;
		if (!regroupDryRunDepth0(asset.mesh, cfg, depth0, depth0.depth0_group, NULL, &dry, &err) || dry.groups.empty())
		{
			fprintf(stderr, "self-test: dry-run failed for %s: %s\n", asset.name.c_str(), err.c_str());
			return 1;
		}
		printf("self-test %s moves %zu groups %d dry groups %zu\n", asset.name.c_str(), moves.size(), depth0.depth0_group_count, dry.groups.size());
	}
	printf("self-test passed\n");
	return 0;
}

static int cmdRun(const std::string& outdir, const std::vector<Asset>& assets, const FloorTable& floors)
{
	mkdirp(outdir);
	FILE* moves_f = openOut(outdir + "/legal_moves.jsonl");
	FILE* scores_f = openOut(outdir + "/scores_before_bake.jsonl");
	FILE* ledger_f = openOut(outdir + "/move_ledger.jsonl");
	FILE* bakes_f = openOut(outdir + "/unique_bakes.jsonl");
	FILE* gates_f = openOut(outdir + "/gate_diagnostics.jsonl");
	FILE* views_f = openOut(outdir + "/views.csv");
	FILE* cost_f = openOut(outdir + "/estimator_cost.csv");
	FILE* keys_f = openOut(outdir + "/legal_move_keys.txt");
	if (!moves_f || !scores_f || !ledger_f || !bakes_f || !gates_f || !views_f || !cost_f || !keys_f)
		return 1;
	writeViewHeader(views_f);
	fprintf(cost_f, "asset,bake_hash,thr,prep_ms,a2_ms,exact_ms,a2_tris,exact_tris,nesting_fail\n");

	clodConfig cfg = clodDefaultConfig(128);
	int total_moves = 0;
	for (const Asset& asset : assets)
	{
		printf("audit %s\n", asset.name.c_str());
		fflush(stdout);
		RefCache cache;
		buildRefs(asset, cache);

		LodBake stock = regroupBakeStock(asset.mesh, cfg);
		std::string stock_hash = regroupBakeHash(stock);
		LodBake depth0;
		std::string err;
		if (!regroupCaptureDepth0(asset.mesh, cfg, &depth0, &err))
		{
			fprintf(stderr, "capture failed for %s\n", asset.name.c_str());
			return 1;
		}
		std::vector<LegalMove> moves = regroupEnumerateMoves(asset.mesh, cfg, depth0);
		int expect = expectedMoves(asset.name);
		if (expect >= 0 && int(moves.size()) != expect)
		{
			fprintf(stderr, "%s legal moves %zu, expected %d\n", asset.name.c_str(), moves.size(), expect);
			return 1;
		}
		total_moves += int(moves.size());
		int swaps = 0, xfers = 0;
		for (const LegalMove& m : moves)
		{
			if (m.edit.kind == RegroupSwap)
				swaps++;
			else
				xfers++;
			fprintf(keys_f, "%s %s\n", asset.name.c_str(), m.key.c_str());
		}
		fprintf(moves_f, "{\"asset\":\"%s\",\"depth0_groups\":%d,\"depth0_clusters\":%zu,\"legal_moves\":%zu,\"swaps\":%d,\"transfers\":%d,\"stock_hash\":\"%s\"}\n",
		    asset.name.c_str(), depth0.depth0_group_count, depth0.depth0_ids.size(), moves.size(), swaps, xfers, stock_hash.c_str());
		fflush(moves_f);

		Depth0DryResult stock_dry;
		if (!regroupDryRunDepth0(asset.mesh, cfg, depth0, depth0.depth0_group, NULL, &stock_dry, &err))
		{
			fprintf(stderr, "stock dry-run failed for %s: %s\n", asset.name.c_str(), err.c_str());
			return 1;
		}

		struct ScoreRow
		{
			std::string key;
			double score;
			double stock_work;
			double edit_work;
			double radius_delta;
			double error_delta;
			double dry_ms;
			int affected;
			int lock_delta;
			int shared_edges;
		};
		std::vector<ScoreRow> scores;
		scores.reserve(moves.size());

		// Score every move before any full bake or view evaluation.
		for (const LegalMove& mv : moves)
		{
			std::vector<int> group_of;
			std::string why;
			if (!regroupApplyEdits(depth0, std::vector<RegroupEdit>(1, mv.edit), &group_of, &why))
			{
				fprintf(stderr, "apply failed %s %s\n", asset.name.c_str(), mv.key.c_str());
				return 1;
			}
			double t0 = nowSec();
			Depth0DryResult dry;
			if (!regroupDryRunDepth0(asset.mesh, cfg, depth0, group_of, &stock_dry, &dry, &why))
			{
				fprintf(stderr, "dry-run failed %s %s: %s\n", asset.name.c_str(), mv.key.c_str(), why.c_str());
				return 1;
			}
			double dry_ms = (nowSec() - t0) * 1000.0;
			std::vector<int> affected = dry.affected;
			if (affected.empty())
			{
				affected.push_back(mv.group_a);
				if (mv.group_b != mv.group_a)
					affected.push_back(mv.group_b);
			}
			double stock_work = patchWork(stock_dry, affected, cache);
			double edit_work = patchWork(dry, affected, cache);
			double radius_delta = 0, error_delta = 0;
			for (int g : affected)
			{
				radius_delta += double(dry.groups[size_t(g)].radius) - double(stock_dry.groups[size_t(g)].radius);
				double se = stock_dry.groups[size_t(g)].error == FLT_MAX ? 0.0 : double(stock_dry.groups[size_t(g)].error);
				double ee = dry.groups[size_t(g)].error == FLT_MAX ? 0.0 : double(dry.groups[size_t(g)].error);
				error_delta += ee - se;
			}
			ScoreRow row = {};
			row.key = mv.key;
			row.score = edit_work - stock_work;
			row.stock_work = stock_work;
			row.edit_work = edit_work;
			row.radius_delta = radius_delta;
			row.error_delta = error_delta;
			row.dry_ms = dry_ms;
			row.affected = int(affected.size());
			row.lock_delta = mv.lock_delta;
			row.shared_edges = mv.shared_edges;
			scores.push_back(row);
			fprintf(scores_f,
			    "{\"asset\":\"%s\",\"edit\":\"%s\",\"score\":%.8f,\"stock_patch\":%.8f,\"edit_patch\":%.8f,\"radius_delta\":%.8f,\"error_delta\":%.8f,\"affected\":%d,\"lock_delta\":%d,\"shared_edges\":%d,\"dry_ms\":%.4f}\n",
			    asset.name.c_str(), mv.key.c_str(), row.score, row.stock_work, row.edit_work, row.radius_delta, row.error_delta, row.affected, row.lock_delta, row.shared_edges, row.dry_ms);
		}
		fflush(scores_f);
		printf("%s scored %zu moves before bake\n", asset.name.c_str(), scores.size());
		fflush(stdout);

		std::vector<ViewRow> stock_rows;
		evalBake(asset, stock, stock_hash, "stock", cache, stock_rows);
		writeViews(views_f, stock_rows);
		HardDiag stock_hard = diagnoseHard(stock, stock, asset.mesh);
		CutGateResult stock_gate = labelBake(asset.name, floors, stock_rows, stock_rows, stock_hard);
		fprintf(gates_f,
		    "{\"asset\":\"%s\",\"bake_hash\":\"%s\",\"move_key\":\"stock\",\"disposition\":\"%s\",\"q0\":%d,\"unscored\":%d,\"hard_valid\":%d,\"dag_ok\":%d,\"stuck_ok\":%d,\"seams_applicable\":%d,\"hausdorff\":\"skipped\",\"stuck_groups\":%d,\"stuck_rate\":%.6f,\"reason\":\"%s\"}\n",
		    asset.name.c_str(), stock_hash.c_str(), stock_gate.disposition.c_str(), stock_gate.q0, stock_gate.unscored, stock_gate.hard_valid,
		    stock_hard.dag_ok, stock_hard.stuck_ok, stock_hard.seams_applicable, stock_hard.stuck_groups, stock_hard.stuck_rate, stock_gate.reason.c_str());
		fprintf(bakes_f,
		    "{\"asset\":\"%s\",\"bake_hash\":\"%s\",\"move_key\":\"stock\",\"disposition\":\"%s\",\"q0\":%d,\"work_four\":%.6f,\"work_official\":%.6f,\"duplicate_of_stock\":1}\n",
		    asset.name.c_str(), stock_hash.c_str(), stock_gate.disposition.c_str(), stock_gate.q0, meanTris(stock_rows, false), meanTris(stock_rows, true));

		for (int thr : kThresholds)
		{
			EstimateCost est = estimateIsolated(stock, pixelThreshold(thr), cache);
			fprintf(cost_f, "%s,%s,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%d\n",
			    asset.name.c_str(), stock_hash.c_str(), thr, est.prep_ms, est.a2_ms, est.exact_ms, est.a2_tris, est.exact_tris, est.nesting_fail);
		}

		std::map<std::string, std::string> hash_owner;
		hash_owner[stock_hash] = "stock";
		std::map<std::string, std::vector<ViewRow>> baked_rows;
		baked_rows[stock_hash] = stock_rows;

		for (size_t mi = 0; mi < moves.size(); ++mi)
		{
			const LegalMove& mv = moves[mi];
			const ScoreRow& sc = scores[mi];
			double t0 = nowSec();
			std::string why;
			LodBake bake = regroupBakeEdited(asset.mesh, cfg, std::vector<RegroupEdit>(1, mv.edit), &why);
			double bake_ms = (nowSec() - t0) * 1000.0;
			if (bake.groups.empty())
			{
				fprintf(ledger_f,
				    "{\"asset\":\"%s\",\"edit\":\"%s\",\"status\":\"invalid\",\"reason\":\"%s\",\"score\":%.8f,\"bake_ms\":%.3f}\n",
				    asset.name.c_str(), mv.key.c_str(), why.c_str(), sc.score, bake_ms);
				continue;
			}
			std::string hash = regroupBakeHash(bake);
			int cached = hash_owner.count(hash) ? 1 : 0;
			if (!cached)
			{
				std::vector<ViewRow> rows;
				evalBake(asset, bake, hash, mv.key, cache, rows);
				writeViews(views_f, rows);
				fflush(views_f);
				baked_rows[hash] = rows;
				hash_owner[hash] = mv.key;
				HardDiag hard = diagnoseHard(bake, stock, asset.mesh);
				CutGateResult gate = labelBake(asset.name, floors, stock_rows, rows, hard);
				fprintf(gates_f,
				    "{\"asset\":\"%s\",\"bake_hash\":\"%s\",\"move_key\":\"%s\",\"disposition\":\"%s\",\"q0\":%d,\"q1_1x\":%d,\"q1_2x\":%d,\"q1_4x\":%d,\"iou_only\":%d,\"unscored\":%d,\"hard_valid\":%d,\"dag_ok\":%d,\"stuck_ok\":%d,\"seams_applicable\":%d,\"hausdorff\":\"skipped\",\"stuck_groups\":%d,\"stuck_rate\":%.6f,\"reason\":\"%s\"",
				    asset.name.c_str(), hash.c_str(), mv.key.c_str(), gate.disposition.c_str(), gate.q0, gate.q1_1x, gate.q1_2x, gate.q1_4x, gate.iou_only, gate.unscored, gate.hard_valid,
				    hard.dag_ok, hard.stuck_ok, hard.seams_applicable, hard.stuck_groups, hard.stuck_rate, gate.reason.c_str());
				for (const CutGateThr& t : gate.thresholds)
				{
					fprintf(gates_f, ",\"thr%d\":{\"iou\":%.8f,\"depth\":%.8f,\"normal\":%.6f,\"iou_loss\":%.8f,\"p95\":%.8f,\"worst\":%.8f,\"q0_iou\":%d,\"q0_depth\":%d,\"q0_normal\":%d}",
					    t.thr, t.mean_iou, t.mean_depth, t.mean_normal, t.iou_loss, t.iou_p95, t.iou_worst, t.q0_iou, t.q0_depth, t.q0_normal);
				}
				fprintf(gates_f, "}\n");
				fprintf(bakes_f,
				    "{\"asset\":\"%s\",\"bake_hash\":\"%s\",\"move_key\":\"%s\",\"disposition\":\"%s\",\"q0\":%d,\"q1_1x\":%d,\"work_four\":%.6f,\"work_official\":%.6f,\"duplicate_of_stock\":%d}\n",
				    asset.name.c_str(), hash.c_str(), mv.key.c_str(), gate.disposition.c_str(), gate.q0, gate.q1_1x, meanTris(rows, false), meanTris(rows, true), hash == stock_hash ? 1 : 0);
				for (int thr : kThresholds)
				{
					EstimateCost est = estimateIsolated(bake, pixelThreshold(thr), cache);
					fprintf(cost_f, "%s,%s,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%d\n",
					    asset.name.c_str(), hash.c_str(), thr, est.prep_ms, est.a2_ms, est.exact_ms, est.a2_tris, est.exact_tris, est.nesting_fail);
				}
				fflush(gates_f);
				fflush(bakes_f);
				fflush(cost_f);
			}
			const std::vector<ViewRow>& rows = baked_rows[hash];
			CutGateResult gate = labelBake(asset.name, floors, stock_rows, rows, diagnoseHard(bake, stock, asset.mesh));
			fprintf(ledger_f,
			    "{\"asset\":\"%s\",\"edit\":\"%s\",\"status\":\"baked\",\"bake_hash\":\"%s\",\"cached\":%d,\"disposition\":\"%s\",\"q0\":%d,\"score\":%.8f,\"work_four\":%.6f,\"work_official\":%.6f,\"stock_four\":%.6f,\"stock_official\":%.6f,\"lock_delta\":%d,\"shared_edges\":%d,\"dry_ms\":%.4f,\"bake_ms\":%.3f,\"kind\":\"%s\"}\n",
			    asset.name.c_str(), mv.key.c_str(), hash.c_str(), cached, gate.disposition.c_str(), gate.q0, sc.score,
			    meanTris(rows, false), meanTris(rows, true), meanTris(stock_rows, false), meanTris(stock_rows, true),
			    mv.lock_delta, mv.shared_edges, sc.dry_ms, bake_ms, mv.edit.kind == RegroupSwap ? "swap" : "transfer");
			fflush(ledger_f);
			printf("%s %s %s hash %s %s work %.3f score %.3f cached %d\n",
			    asset.name.c_str(), mv.key.c_str(), gate.disposition.c_str(), hash.c_str(), cached ? "cache" : "eval", meanTris(rows, false), sc.score, cached);
			fflush(stdout);
		}
	}

	fclose(moves_f);
	fclose(scores_f);
	fclose(ledger_f);
	fclose(bakes_f);
	fclose(gates_f);
	fclose(views_f);
	fclose(cost_f);
	fclose(keys_f);
	if (total_moves != 270)
	{
		fprintf(stderr, "expected 270 legal moves, got %d\n", total_moves);
		return 1;
	}
	printf("audit finished %d moves\n", total_moves);
	return 0;
}

static std::string assetName(const std::string& path)
{
	std::string p = path;
	size_t slash = p.find_last_of("/\\");
	if (slash != std::string::npos)
		p = p.substr(slash + 1);
	size_t dot = p.find_last_of('.');
	if (dot != std::string::npos)
		p = p.substr(0, dot);
	return p;
}

int main(int argc, char** argv)
{
	std::string outdir = "research/experiments/clod-move-audit-20261225";
	std::string floors = "research/experiments/clod-cut-20261225/captured/floors.json";
	bool self_test = false;
	bool run = false;
	std::vector<std::string> objs;
	for (int i = 1; i < argc; ++i)
	{
		if (!strcmp(argv[i], "--self-test"))
			self_test = true;
		else if (!strcmp(argv[i], "--run"))
			run = true;
		else if (!strcmp(argv[i], "--out") && i + 1 < argc)
			outdir = argv[++i];
		else if (!strcmp(argv[i], "--floors") && i + 1 < argc)
			floors = argv[++i];
		else if (!strcmp(argv[i], "--obj") && i + 1 < argc)
			objs.push_back(argv[++i]);
		else
		{
			fprintf(stderr, "usage: clusterlod_move_audit --self-test|--run --out dir --obj path [--obj path]\n");
			return 1;
		}
	}
	if (objs.empty())
	{
		objs.push_back("research/meshes/teapot.obj");
		objs.push_back("research/meshes/bunny.obj");
		objs.push_back("research/meshes/spot.obj");
	}
	std::vector<Asset> assets;
	for (const std::string& path : objs)
	{
		Asset a;
		a.path = path;
		a.name = assetName(path);
		if (a.name == "dragon" || a.name == "pirate")
		{
			fprintf(stderr, "refusing held-out asset %s\n", a.name.c_str());
			return 1;
		}
		if (!loadObj(path.c_str(), a.mesh))
		{
			fprintf(stderr, "cannot load %s\n", path.c_str());
			return 1;
		}
		assets.push_back(a);
	}
	if (self_test)
		return cmdSelfTest(assets);
	if (run)
	{
		FloorTable table;
		if (!loadFloors(floors.c_str(), table))
		{
			fprintf(stderr, "cannot load floors %s\n", floors.c_str());
			return 1;
		}
		return cmdRun(outdir, assets, table);
	}
	fprintf(stderr, "specify --self-test or --run\n");
	return 1;
}
