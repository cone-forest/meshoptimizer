// Visual validation: bake stock / DiffSimp / Q0-converge arms and export
// DAG cuts at multiple camera distances for CuRast + soft-raster screenshots.
// Research tooling only — not a product preset.

#define CLUSTERLOD_IMPLEMENTATION
#include "meshoptimizer.h"
#include "clusterlod.h"
#include "clusterlod_diffsimp.h"
#include "clusterlod_curast_hook.h"
#include "clod_visual_ppm.h"
#include "diffsimp/src/history_internal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

static bool loadPPM(const char* path, std::vector<uint8_t>& rgb, int& w, int& h)
{
	FILE* f = fopen(path, "rb");
	if (!f)
		return false;
	char magic[8];
	if (fscanf(f, "%7s", magic) != 1 || strcmp(magic, "P6") != 0)
	{
		fclose(f);
		return false;
	}
	int maxv = 0;
	if (fscanf(f, "%d %d %d", &w, &h, &maxv) != 3)
	{
		fclose(f);
		return false;
	}
	fgetc(f);
	rgb.resize(size_t(w * h * 3));
	size_t n = fread(rgb.data(), 1, rgb.size(), f);
	fclose(f);
	return n == rgb.size() && maxv == 255;
}

static const float kFovyDeg = 45.f;
static const int kResW = 1920;
static const int kResH = 1080;
static const float kThrPx = 2.f; // fixed screen-space threshold; distance varies the cut
static const int kNumDistances = 10;
static const float kDistanceScales[kNumDistances] = {
    1.2f, 1.45f, 1.75f, 2.1f, 2.6f, 3.3f, 4.2f, 5.5f, 8.0f, 12.0f};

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

struct Vec3
{
	float x, y, z;
};

static Vec3 v3(float x, float y, float z) { return {x, y, z}; }
static Vec3 add(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static Vec3 sub(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static Vec3 scale(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
static float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static Vec3 cross(Vec3 a, Vec3 b)
{
	return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static float len(Vec3 a) { return sqrtf(dot(a, a)); }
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
		bake->snapshots.push_back(std::move(snap));
	}

	rec.clusters.resize(cluster_count);
	for (size_t i = 0; i < cluster_count; ++i)
	{
		rec.clusters[i].refined = clusters[i].refined;
		rec.clusters[i].indices.assign(clusters[i].indices, clusters[i].indices + clusters[i].index_count);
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

static void meshBounds(const std::vector<float>& positions, Vec3& center, float& radius)
{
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

static std::string meshStem(const char* path)
{
	const char* slash = strrchr(path, '/');
	const char* base = slash ? slash + 1 : path;
	std::string s(base);
	size_t dot = s.find_last_of('.');
	if (dot != std::string::npos)
		s = s.substr(0, dot);
	return s;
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

static CutGeom packUnique(const CutGeom& in)
{
	std::vector<int> remap(in.positions.size() / 3, -1);
	CutGeom out;
	out.positions.reserve(in.indices.size());
	out.indices.reserve(in.indices.size());
	for (unsigned int idx : in.indices)
	{
		if (remap[idx] < 0)
		{
			remap[idx] = int(out.positions.size() / 3);
			out.positions.push_back(in.positions[idx * 3 + 0]);
			out.positions.push_back(in.positions[idx * 3 + 1]);
			out.positions.push_back(in.positions[idx * 3 + 2]);
		}
		out.indices.push_back(unsigned(remap[idx]));
	}
	return out;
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

// Q0 shipping recipe from converge-report pass 2 (stock arm).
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

static void usage()
{
	fprintf(stderr,
	    "usage: clusterlod_visual_validate --obj PATH --out-dir DIR --arm stock|diffsimp|converge\n"
	    "       [--screens-dir DIR] [--albedo-ppm PATH] [--max-diffsimp-tris N]\n"
	    "       [--max-screen-tris N]  (default 400000; skip denser soft-rasters)\n");
}

int main(int argc, char** argv)
{
	const char* obj_path = NULL;
	const char* out_dir = NULL;
	const char* arm = NULL;
	const char* screens_dir = NULL;
	const char* albedo_ppm = NULL;
	size_t max_diffsimp_tris = 120000;
	size_t max_screen_tris = 400000;

	for (int i = 1; i < argc; ++i)
	{
		if (!strcmp(argv[i], "--obj") && i + 1 < argc)
			obj_path = argv[++i];
		else if (!strcmp(argv[i], "--out-dir") && i + 1 < argc)
			out_dir = argv[++i];
		else if (!strcmp(argv[i], "--arm") && i + 1 < argc)
			arm = argv[++i];
		else if (!strcmp(argv[i], "--screens-dir") && i + 1 < argc)
			screens_dir = argv[++i];
		else if (!strcmp(argv[i], "--albedo-ppm") && i + 1 < argc)
			albedo_ppm = argv[++i];
		else if (!strcmp(argv[i], "--max-diffsimp-tris") && i + 1 < argc)
			max_diffsimp_tris = (size_t)strtoull(argv[++i], NULL, 10);
		else if (!strcmp(argv[i], "--max-screen-tris") && i + 1 < argc)
			max_screen_tris = (size_t)strtoull(argv[++i], NULL, 10);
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
	if (!obj_path || !out_dir || !arm)
	{
		usage();
		return 1;
	}

	std::vector<float> positions;
	std::vector<unsigned int> indices;
	if (!loadObj(obj_path, positions, indices))
		return 1;

	std::string mesh = meshStem(obj_path);
	size_t tris = indices.size() / 3;
	printf("mesh=%s verts=%zu tris=%zu arm=%s\n", mesh.c_str(), positions.size() / 3, tris, arm);

	bool use_diffsimp = false;
	clodConfig config = clodDefaultConfig(128);
	const char* method = arm;
	if (!strcmp(arm, "stock"))
	{
		use_diffsimp = false;
		config = clodDefaultConfig(128);
	}
	else if (!strcmp(arm, "diffsimp"))
	{
		if (tris > max_diffsimp_tris)
		{
			fprintf(stderr, "skip DiffSimp for %s (%zu tris > %zu cap)\n", mesh.c_str(), tris, max_diffsimp_tris);
			return 2;
		}
		use_diffsimp = true;
		config = clodDefaultConfig(128);
	}
	else if (!strcmp(arm, "converge"))
	{
		use_diffsimp = false;
		config = convergeQ0Config();
		method = "converge";
	}
	else
	{
		fprintf(stderr, "unknown arm %s\n", arm);
		return 1;
	}

	auto t0 = std::chrono::steady_clock::now();
	EvalBake bake = runBake(positions, indices, config, use_diffsimp);
	auto t1 = std::chrono::steady_clock::now();
	double bake_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
	printf("bake groups=%zu bake_ms=%.1f\n", bake.groups.size(), bake_ms);

	std::vector<uint8_t> tex;
	int tw = 512, th = 512;
	if (albedo_ppm && loadPPM(albedo_ppm, tex, tw, th))
		printf("albedo %s %dx%d\n", albedo_ppm, tw, th);
	else
		makeCheckerTex(tex, tw, 16);

	if (screens_dir)
	{
		std::error_code ec;
		std::filesystem::create_directories(screens_dir, ec);
	}

	Vec3 center;
	float radius;
	meshBounds(positions, center, radius);
	float fovy = kFovyDeg * float(M_PI) / 180.f;
	float proj = 1.f / tanf(fovy * 0.5f);
	float znear = 0.01f * radius;
	float threshold = kThrPx * 1e-3f;

	std::vector<CurastExportResult> exports;
	for (int di = 0; di < kNumDistances; ++di)
	{
		float dist = kDistanceScales[di] * radius;
		// Fixed view direction (first icosahedron-ish): +Z biased
		Vec3 dir = norm(v3(0.2f, 0.35f, 1.f));
		Vec3 eye = add(center, scale(dir, dist));

		auto a0 = std::chrono::steady_clock::now();
		CutGeom cut = assembleCutWithSnapshots(bake, positions, eye.x, eye.y, eye.z, proj, znear, threshold);
		CutGeom packed = packUnique(cut);
		auto a1 = std::chrono::steady_clock::now();
		float assemble_ms = float(std::chrono::duration<double, std::milli>(a1 - a0).count());

		CurastCutDump dump = {};
		dump.mesh = mesh.c_str();
		dump.method = method;
		dump.config_id = di; // reuse field as distance index for uniqueness
		dump.thr_px = int(kThrPx);
		dump.camera.eye[0] = eye.x;
		dump.camera.eye[1] = eye.y;
		dump.camera.eye[2] = eye.z;
		dump.camera.lookat[0] = center.x;
		dump.camera.lookat[1] = center.y;
		dump.camera.lookat[2] = center.z;
		dump.camera.fovy_deg = kFovyDeg;
		dump.camera.znear = znear;
		dump.camera.proj_px = proj;
		dump.camera.resolution[0] = kResW;
		dump.camera.resolution[1] = kResH;
		dump.positions = packed.positions.data();
		dump.vertex_count = packed.positions.size() / 3;
		dump.indices = packed.indices.data();
		dump.index_count = packed.indices.size();
		dump.has_cut_assemble_ms = true;
		dump.cut_assemble_ms = assemble_ms;

		// Custom cut id: mesh_arm_dXX (override via rewriting after export)
		CurastExportResult er;
		if (!exportCutForCurast(out_dir, dump, &er))
		{
			fprintf(stderr, "export failed d=%d\n", di);
			return 1;
		}

		// Rename files to stable visual ids
		char want_id[256];
		snprintf(want_id, sizeof(want_id), "%s_%s_d%02d", mesh.c_str(), method, di);
		namespace fs = std::filesystem;
		fs::path cuts = fs::path(out_dir) / "cuts";
		auto rename_side = [&](const std::string& old_rel, const char* suffix) {
			fs::path oldp = fs::path(out_dir) / old_rel;
			fs::path newp = cuts / (std::string(want_id) + suffix);
			std::error_code ec;
			fs::rename(oldp, newp, ec);
			if (ec)
				fs::copy_file(oldp, newp, fs::copy_options::overwrite_existing, ec);
		};
		rename_side(er.json_rel, ".json");
		rename_side(er.pos_rel, ".pos.f32");
		rename_side(er.idx_rel, ".idx.u32");

		// Patch JSON cut_id / paths / distance metadata
		fs::path jp = cuts / (std::string(want_id) + ".json");
		FILE* js = fopen(jp.string().c_str(), "wb");
		if (!js)
			return 1;
		fprintf(js, "{\n");
		fprintf(js, "  \"schema\": \"%s\",\n", kCurastCutExportSchema);
		fprintf(js, "  \"mesh\": \"%s\",\n", mesh.c_str());
		fprintf(js, "  \"method\": \"%s\",\n", method);
		fprintf(js, "  \"arm\": \"%s\",\n", arm);
		fprintf(js, "  \"distance_index\": %d,\n", di);
		fprintf(js, "  \"distance_scale\": %.6g,\n", kDistanceScales[di]);
		fprintf(js, "  \"camera_distance\": %.8g,\n", dist);
		fprintf(js, "  \"mesh_radius\": %.8g,\n", radius);
		fprintf(js, "  \"config_id\": %d,\n", di);
		fprintf(js, "  \"thr_px\": %d,\n", int(kThrPx));
		fprintf(js, "  \"resolution\": [%d, %d],\n", kResW, kResH);
		fprintf(js, "  \"fovy_deg\": %.6g,\n", kFovyDeg);
		fprintf(js, "  \"znear\": %.8g,\n", znear);
		fprintf(js, "  \"proj_px\": %.8g,\n", proj);
		fprintf(js, "  \"eye\": [%.8g, %.8g, %.8g],\n", eye.x, eye.y, eye.z);
		fprintf(js, "  \"lookat\": [%.8g, %.8g, %.8g],\n", center.x, center.y, center.z);
		fprintf(js, "  \"triangle_count\": %d,\n", int(packed.indices.size() / 3));
		fprintf(js, "  \"vertex_count\": %d,\n", int(packed.positions.size() / 3));
		fprintf(js, "  \"positions_file\": \"cuts/%s.pos.f32\",\n", want_id);
		fprintf(js, "  \"indices_file\": \"cuts/%s.idx.u32\",\n", want_id);
		fprintf(js, "  \"bake_ms\": %.6g,\n", bake_ms);
		fprintf(js, "  \"timing\": {\n");
		fprintf(js, "    \"schema\": \"%s\",\n", kCurastFrameTimingSchema);
		fprintf(js, "    \"cut_id\": \"%s\",\n", want_id);
		fprintf(js, "    \"cut_assemble_ms\": %.8g,\n", assemble_ms);
		fprintf(js, "    \"curast_visbuffer_pipeline_ms\": null,\n");
		fprintf(js, "    \"full_frame_ms\": null,\n");
		fprintf(js, "    \"num_visible_tris\": null\n");
		fprintf(js, "  }\n");
		fprintf(js, "}\n");
		fclose(js);

		er.cut_id = want_id;
		er.json_rel = std::string("cuts/") + want_id + ".json";
		er.pos_rel = std::string("cuts/") + want_id + ".pos.f32";
		er.idx_rel = std::string("cuts/") + want_id + ".idx.u32";
		er.triangle_count = int(packed.indices.size() / 3);
		er.vertex_count = int(packed.positions.size() / 3);
		exports.push_back(er);
		printf("  d%02d scale=%.2f cut_tris=%d assemble_ms=%.3f\n", di, kDistanceScales[di], er.triangle_count, assemble_ms);

		if (screens_dir && size_t(er.triangle_count) <= max_screen_tris)
		{
			SoftFrame frame(kResW, kResH);
			softRasterCut(frame, packed.positions.data(), packed.positions.size() / 3, packed.indices.data(), packed.indices.size(),
			    eye.x, eye.y, eye.z, center.x, center.y, center.z, kFovyDeg, znear, tex.data(), tw, th);
			std::string ppm = std::string(screens_dir) + "/" + want_id + ".ppm";
			if (!writePPM(ppm.c_str(), frame))
				fprintf(stderr, "ppm write failed %s\n", ppm.c_str());
			else
				printf("    wrote %s\n", ppm.c_str());
		}
		else if (screens_dir)
			printf("    skip screen (cut_tris=%d > max %zu)\n", er.triangle_count, max_screen_tris);
	}

	if (!curastWriteManifest(out_dir, exports))
	{
		fprintf(stderr, "manifest write failed\n");
		return 1;
	}
	printf("wrote %zu cuts under %s\n", exports.size(), out_dir);
	return 0;
}
