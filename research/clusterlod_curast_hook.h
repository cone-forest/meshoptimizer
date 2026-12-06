// CuRast full-frame-time hook (research stub).
//
// full_frame_ms = cut_assemble_ms + curast_visbuffer_pipeline_ms
//
// v1 export: write clusterlod_cut_export/v1 metadata (+ packed bin sidecars)
// under --export-cut-dir. Timing fields start as JSON null until a Vast/CuRast
// runner fills curast_frame_timing/v1 (or a curast_timings_batch/v1 wrapper).
// clusterlod_hierarchy_search ingests those files via --timings-json.
// Does not link or require CuRast.
//
// Camera in the dump matches clusterlod_eval's view 0 (first icosahedron direction,
// fovy 45 deg, znear = 0.01 * mesh_radius). Resolution is the intended visbuffer
// target (1920x1080), not the 256x256 soft-raster used for quality gates.

#pragma once

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <filesystem>
#include <string>
#include <vector>

static const char kCurastCutExportSchema[] = "clusterlod_cut_export/v1";
static const char kCurastFrameTimingSchema[] = "curast_frame_timing/v1";
static const char kCurastTimingsBatchSchema[] = "curast_timings_batch/v1";

struct CurastCamera
{
	float eye[3];
	float lookat[3]; // original-mesh AABB center used by soft-raster / cut assembly
	float fovy_deg;
	float znear;
	float proj_px; // cot(fovy/2); same camera_proj as clod boundsError
	int resolution[2];
};

struct CurastCutDump
{
	const char* mesh;
	const char* method;
	int config_id;
	int thr_px;
	CurastCamera camera;
	const float* positions; // xyz tightly packed, vertex_count entries
	size_t vertex_count;
	const unsigned int* indices; // triangle list, index_count = 3 * triangle_count
	size_t index_count;
	// CPU graph-cut assemble time (assembleCutWithSnapshots + pack). When set,
	// oracle must use this for cut_assemble_ms instead of file I/O + H2D.
	bool has_cut_assemble_ms;
	float cut_assemble_ms;
};

struct CurastFrameTiming
{
	const char* schema;
	const char* cut_id;
	// Timing fields are optional until Vast; stub leaves them unset (JSON null).
	bool has_cut_assemble_ms;
	float cut_assemble_ms;
	bool has_curast_visbuffer_pipeline_ms;
	float curast_visbuffer_pipeline_ms;
	bool has_full_frame_ms;
	float full_frame_ms;
	bool has_num_visible_tris;
	int num_visible_tris;
	int num_small;
	int num_large;
	int num_massive;
	bool has_stage_counts;
};

struct CurastExportResult
{
	std::string cut_id;
	std::string json_rel; // relative to export_dir
	std::string pos_rel;
	std::string idx_rel;
	int triangle_count;
	int vertex_count;
};

inline CurastFrameTiming curastTimingStub(const char* cut_id)
{
	CurastFrameTiming t = {};
	t.schema = kCurastFrameTimingSchema;
	t.cut_id = cut_id;
	return t;
}

inline std::string curastMakeCutId(const CurastCutDump& dump)
{
	char buf[256];
	snprintf(buf, sizeof(buf), "%s_%s_cfg%d_thr%d",
	    dump.mesh ? dump.mesh : "mesh",
	    dump.method ? dump.method : "method",
	    dump.config_id,
	    dump.thr_px);
	return std::string(buf);
}

inline bool exportCutForCurast(const char* export_dir, const CurastCutDump& dump, CurastExportResult* out)
{
	if (!export_dir || !dump.positions || !dump.indices)
		return false;

	namespace fs = std::filesystem;
	fs::path root(export_dir);
	fs::path cuts_dir = root / "cuts";
	std::error_code ec;
	fs::create_directories(cuts_dir, ec);
	if (ec)
		return false;

	std::string cut_id = curastMakeCutId(dump);
	fs::path json_path = cuts_dir / (cut_id + ".json");
	fs::path pos_path = cuts_dir / (cut_id + ".pos.f32");
	fs::path idx_path = cuts_dir / (cut_id + ".idx.u32");

	FILE* pos = fopen(pos_path.string().c_str(), "wb");
	if (!pos)
		return false;
	size_t npos = dump.vertex_count * 3;
	if (npos && fwrite(dump.positions, sizeof(float), npos, pos) != npos)
	{
		fclose(pos);
		return false;
	}
	fclose(pos);

	FILE* idx = fopen(idx_path.string().c_str(), "wb");
	if (!idx)
		return false;
	if (dump.index_count && fwrite(dump.indices, sizeof(unsigned int), dump.index_count, idx) != dump.index_count)
	{
		fclose(idx);
		return false;
	}
	fclose(idx);

	int triangle_count = int(dump.index_count / 3);
	FILE* js = fopen(json_path.string().c_str(), "wb");
	if (!js)
		return false;

	fprintf(js, "{\n");
	fprintf(js, "  \"schema\": \"%s\",\n", kCurastCutExportSchema);
	fprintf(js, "  \"mesh\": \"%s\",\n", dump.mesh ? dump.mesh : "");
	fprintf(js, "  \"method\": \"%s\",\n", dump.method ? dump.method : "");
	fprintf(js, "  \"config_id\": %d,\n", dump.config_id);
	fprintf(js, "  \"thr_px\": %d,\n", dump.thr_px);
	fprintf(js, "  \"resolution\": [%d, %d],\n", dump.camera.resolution[0], dump.camera.resolution[1]);
	fprintf(js, "  \"fovy_deg\": %.6g,\n", dump.camera.fovy_deg);
	fprintf(js, "  \"znear\": %.8g,\n", dump.camera.znear);
	fprintf(js, "  \"proj_px\": %.8g,\n", dump.camera.proj_px);
	fprintf(js, "  \"eye\": [%.8g, %.8g, %.8g],\n", dump.camera.eye[0], dump.camera.eye[1], dump.camera.eye[2]);
	fprintf(js, "  \"lookat\": [%.8g, %.8g, %.8g],\n", dump.camera.lookat[0], dump.camera.lookat[1], dump.camera.lookat[2]);
	fprintf(js, "  \"triangle_count\": %d,\n", triangle_count);
	fprintf(js, "  \"vertex_count\": %d,\n", int(dump.vertex_count));
	fprintf(js, "  \"positions_file\": \"cuts/%s.pos.f32\",\n", cut_id.c_str());
	fprintf(js, "  \"indices_file\": \"cuts/%s.idx.u32\",\n", cut_id.c_str());
	fprintf(js, "  \"timing\": {\n");
	fprintf(js, "    \"schema\": \"%s\",\n", kCurastFrameTimingSchema);
	fprintf(js, "    \"cut_id\": \"%s\",\n", cut_id.c_str());
	if (dump.has_cut_assemble_ms)
		fprintf(js, "    \"cut_assemble_ms\": %.8g,\n", dump.cut_assemble_ms);
	else
		fprintf(js, "    \"cut_assemble_ms\": null,\n");
	fprintf(js, "    \"curast_visbuffer_pipeline_ms\": null,\n");
	fprintf(js, "    \"full_frame_ms\": null,\n");
	fprintf(js, "    \"num_visible_tris\": null\n");
	fprintf(js, "  }\n");
	fprintf(js, "}\n");
	fclose(js);

	if (out)
	{
		out->cut_id = cut_id;
		out->json_rel = std::string("cuts/") + cut_id + ".json";
		out->pos_rel = std::string("cuts/") + cut_id + ".pos.f32";
		out->idx_rel = std::string("cuts/") + cut_id + ".idx.u32";
		out->triangle_count = triangle_count;
		out->vertex_count = int(dump.vertex_count);
	}
	return true;
}

inline bool curastWriteManifest(const char* export_dir, const std::vector<CurastExportResult>& cuts)
{
	if (!export_dir)
		return false;

	namespace fs = std::filesystem;
	fs::path path = fs::path(export_dir) / "manifest.json";
	FILE* js = fopen(path.string().c_str(), "wb");
	if (!js)
		return false;

	fprintf(js, "{\n");
	fprintf(js, "  \"schema\": \"%s\",\n", kCurastCutExportSchema);
	fprintf(js, "  \"cuts\": [\n");
	for (size_t i = 0; i < cuts.size(); ++i)
	{
		const CurastExportResult& c = cuts[i];
		fprintf(js, "    {\"id\": \"%s\", \"json\": \"%s\", \"positions\": \"%s\", \"indices\": \"%s\", \"triangle_count\": %d, \"vertex_count\": %d}%s\n",
		    c.cut_id.c_str(), c.json_rel.c_str(), c.pos_rel.c_str(), c.idx_rel.c_str(),
		    c.triangle_count, c.vertex_count,
		    (i + 1 < cuts.size()) ? "," : "");
	}
	fprintf(js, "  ]\n");
	fprintf(js, "}\n");
	fclose(js);
	return true;
}
