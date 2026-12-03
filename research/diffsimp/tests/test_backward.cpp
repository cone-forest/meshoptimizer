#include "test_harness.h"
#include "diffsimp.h"
#include "../src/forward.h"
#include "../src/history_internal.h"
#include <vector>
#include <cstdlib>
#include <cstdio>
#include <string>

static void randomLinearLoss(std::vector<float>& g, size_t vertex_count, unsigned seed)
{
	std::srand(seed);
	g.resize(vertex_count * 3);
	for (size_t i = 0; i < g.size(); ++i)
		g[i] = float(std::rand() / double(RAND_MAX) * 2.0 - 1.0);
}

static float dotLoss(const std::vector<float>& g_out, const float* positions, size_t vertex_count, size_t stride_floats)
{
	double acc = 0.0;
	for (size_t v = 0; v < vertex_count; ++v)
		for (int k = 0; k < 3; ++k)
			acc += double(g_out[3 * v + k]) * double(positions[v * stride_floats + k]);
	return float(acc);
}

static void finiteDifference(std::vector<float>& fd, const std::vector<float>& g_out, const std::vector<float>& pos, const diffsimp_Mesh& mesh0, const diffsimp_History* history, float eps)
{
	fd.assign(pos.size(), 0.f);
	size_t stride = mesh0.vertex_positions_stride / sizeof(float);
	for (size_t k = 0; k < pos.size(); ++k)
	{
		std::vector<float> pos_p = pos, pos_m = pos;
		pos_p[k] += eps;
		pos_m[k] -= eps;
		std::vector<float> out_p(pos.size()), out_m(pos.size());
		std::vector<unsigned int> dest_p(mesh0.index_count), dest_m(mesh0.index_count);
		size_t np = mesh0.index_count, nm = mesh0.index_count;
		diffsimp_Mesh mesh_p = mesh0;
		mesh_p.vertex_positions = pos_p.data();
		diffsimp_Mesh mesh_m = mesh0;
		mesh_m.vertex_positions = pos_m.data();
		diffsimp_replayForward(out_p.data(), dest_p.data(), &np, history, &mesh_p);
		diffsimp_replayForward(out_m.data(), dest_m.data(), &nm, history, &mesh_m);
		float lp = dotLoss(g_out, out_p.data(), mesh0.vertex_count, stride);
		float lm = dotLoss(g_out, out_m.data(), mesh0.vertex_count, stride);
		fd[k] = (lp - lm) / (2.f * eps);
	}
}

TEST(backward_two_triangles_matches_finite_differences)
{
	std::vector<float> pos = {0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 1.f, 1.f, 0.f};
	std::vector<unsigned int> idx = {0, 1, 2, 2, 1, 3};
	diffsimp_Mesh mesh = {};
	mesh.indices = idx.data();
	mesh.index_count = 6;
	mesh.vertex_positions = pos.data();
	mesh.vertex_count = 4;
	mesh.vertex_positions_stride = 12;
	diffsimp_History* history = diffsimp_historyCreate();
	diffsimp_Config config = diffsimp_defaultConfig(3);
	std::vector<unsigned int> dest(6);
	std::vector<float> out(12);
	size_t n = diffsimp_simplify(dest.data(), out.data(), history, &mesh, &config);
	CHECK(n > 0);

	std::vector<float> g_out(4 * 3, 0.f);
	std::vector<int> live(4, 0);
	for (size_t i = 0; i < n; ++i)
		live[dest[i]] = 1;
	for (size_t v = 0; v < 4; ++v)
	{
		if (!live[v])
			continue;
		g_out[3 * v + 0] = 0.3f;
		g_out[3 * v + 1] = -0.1f;
		g_out[3 * v + 2] = 0.2f;
	}

	std::vector<float> g_in(4 * 3, 0.f);
	diffsimp_backwardCpu(g_in.data(), g_out.data(), history, &mesh);

	std::vector<float> fd;
	finiteDifference(fd, g_out, pos, mesh, history, 1e-4f);
	CHECK(relL2(g_in.data(), fd.data(), 12) < 5e-3f);

	diffsimp_historyDestroy(history);
}

TEST(backward_locked_vertices_match_finite_differences)
{
	std::vector<float> pos = {0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 1.f, 1.f, 0.f};
	std::vector<unsigned int> idx = {0, 1, 2, 2, 1, 3};
	unsigned char locks[4] = {1, 1, 0, 0};
	diffsimp_Mesh mesh = {};
	mesh.indices = idx.data();
	mesh.index_count = 6;
	mesh.vertex_positions = pos.data();
	mesh.vertex_count = 4;
	mesh.vertex_positions_stride = 12;
	mesh.vertex_lock = locks;
	diffsimp_History* history = diffsimp_historyCreate();
	diffsimp_Config config = diffsimp_defaultConfig(3);
	std::vector<unsigned int> dest(6);
	std::vector<float> out(12);
	size_t n = diffsimp_simplify(dest.data(), out.data(), history, &mesh, &config);
	CHECK(n > 0);
	CHECK_NEAR(out[0], 0.f, 1e-8);
	CHECK_NEAR(out[3], 1.f, 1e-8);

	std::vector<float> g_out(12, 0.f);
	for (size_t i = 0; i < n; ++i)
	{
		g_out[3 * dest[i] + 0] = 0.4f;
		g_out[3 * dest[i] + 1] = -0.2f;
		g_out[3 * dest[i] + 2] = 0.1f;
	}
	std::vector<float> g_in(12, 0.f);
	diffsimp_backwardCpu(g_in.data(), g_out.data(), history, &mesh);
	std::vector<float> fd;
	finiteDifference(fd, g_out, pos, mesh, history, 1e-4f);
	CHECK(relL2(g_in.data(), fd.data(), 12) < 5e-3f);
	diffsimp_historyDestroy(history);
}

TEST(backward_random_linear_loss_on_cube)
{
	std::vector<float> pos = {
		-1.f, -1.f, -1.f,  1.f, -1.f, -1.f,  1.f, 1.f, -1.f,  -1.f, 1.f, -1.f,
		-1.f, -1.f,  1.f,  1.f, -1.f,  1.f,  1.f, 1.f,  1.f,  -1.f, 1.f,  1.f,
	};
	std::vector<unsigned int> idx = {
		0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6,
		0, 4, 5, 0, 5, 1, 2, 6, 7, 2, 7, 3,
		0, 3, 7, 0, 7, 4, 1, 5, 6, 1, 6, 2,
	};
	diffsimp_Mesh mesh = {};
	mesh.indices = idx.data();
	mesh.index_count = idx.size();
	mesh.vertex_positions = pos.data();
	mesh.vertex_count = 8;
	mesh.vertex_positions_stride = 12;
	diffsimp_History* history = diffsimp_historyCreate();
	diffsimp_Config config = diffsimp_defaultConfig(4);
	std::vector<unsigned int> dest(idx.size());
	std::vector<float> out(pos.size());
	size_t n = diffsimp_simplify(dest.data(), out.data(), history, &mesh, &config);
	CHECK(n > 0);
	std::vector<float> g_out;
	randomLinearLoss(g_out, 8, /*seed=*/1);
	std::vector<float> g_in(24, 0.f);
	diffsimp_backwardCpu(g_in.data(), g_out.data(), history, &mesh);
	std::vector<float> fd;
	finiteDifference(fd, g_out, pos, mesh, history, 1e-4f);
	CHECK(relL2(g_in.data(), fd.data(), 24) < 5e-3f);
	diffsimp_historyDestroy(history);
}

static bool writeFloatFile(const char* path, const float* data, size_t count)
{
	FILE* f = std::fopen(path, "wb");
	if (!f)
		return false;
	const bool ok = std::fwrite(data, sizeof(float), count, f) == count;
	std::fclose(f);
	return ok;
}

static bool readFloatFile(const char* path, std::vector<float>& out, size_t count)
{
	FILE* f = std::fopen(path, "rb");
	if (!f)
		return false;
	out.resize(count);
	const bool ok = std::fread(out.data(), sizeof(float), count, f) == count;
	std::fclose(f);
	return ok;
}

TEST(history_roundtrip_file)
{
	std::vector<float> pos = {
		-1.f, -1.f, -1.f,  1.f, -1.f, -1.f,  1.f, 1.f, -1.f,  -1.f, 1.f, -1.f,
		-1.f, -1.f,  1.f,  1.f, -1.f,  1.f,  1.f, 1.f,  1.f,  -1.f, 1.f,  1.f,
	};
	std::vector<unsigned int> idx = {
		0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6,
		0, 4, 5, 0, 5, 1, 2, 6, 7, 2, 7, 3,
		0, 3, 7, 0, 7, 4, 1, 5, 6, 1, 6, 2,
	};
	diffsimp_Mesh mesh = {};
	mesh.indices = idx.data();
	mesh.index_count = idx.size();
	mesh.vertex_positions = pos.data();
	mesh.vertex_count = 8;
	mesh.vertex_positions_stride = 12;
	diffsimp_History* history = diffsimp_historyCreate();
	diffsimp_Config config = diffsimp_defaultConfig(4);
	std::vector<unsigned int> dest(idx.size());
	std::vector<float> out(pos.size());
	diffsimp_simplify(dest.data(), out.data(), history, &mesh, &config);

	const size_t pass_count = diffsimp_historyPassCount(history);
	const size_t collapse_count = diffsimp_historyCollapseCount(history);
	CHECK(pass_count >= 1);
	CHECK(collapse_count >= 1);

	const char* path = "/tmp/diffsimp_history_roundtrip.bin";
	CHECK(diffsimp_historySave(history, path) == 0);

	diffsimp_History* loaded = diffsimp_historyLoad(path);
	CHECK(loaded != nullptr);
	CHECK(diffsimp_historyPassCount(loaded) == pass_count);
	CHECK(diffsimp_historyCollapseCount(loaded) == collapse_count);

	size_t loaded_collapse = 0;
	for (const diffsimp_Pass& pass : loaded->passes)
	{
		for (const diffsimp_Round& round : pass.rounds)
			loaded_collapse += round.collapses.size();
	}
	CHECK(loaded_collapse == collapse_count);

	diffsimp_historyDestroy(loaded);
	diffsimp_historyDestroy(history);
}

TEST(pytorch_replay_optional)
{
	const char* pytest = std::getenv("DIFFSIMP_PYTORCH");
	if (!pytest || std::string(pytest) == "0")
		return;

	std::vector<float> pos = {
		-1.f, -1.f, -1.f,  1.f, -1.f, -1.f,  1.f, 1.f, -1.f,  -1.f, 1.f, -1.f,
		-1.f, -1.f,  1.f,  1.f, -1.f,  1.f,  1.f, 1.f,  1.f,  -1.f, 1.f,  1.f,
	};
	std::vector<unsigned int> idx = {
		0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6,
		0, 4, 5, 0, 5, 1, 2, 6, 7, 2, 7, 3,
		0, 3, 7, 0, 7, 4, 1, 5, 6, 1, 6, 2,
	};
	diffsimp_Mesh mesh = {};
	mesh.indices = idx.data();
	mesh.index_count = idx.size();
	mesh.vertex_positions = pos.data();
	mesh.vertex_count = 8;
	mesh.vertex_positions_stride = 12;
	diffsimp_History* history = diffsimp_historyCreate();
	diffsimp_Config config = diffsimp_defaultConfig(4);
	std::vector<unsigned int> dest(idx.size());
	std::vector<float> out(pos.size());
	diffsimp_simplify(dest.data(), out.data(), history, &mesh, &config);

	std::vector<float> g_out;
	randomLinearLoss(g_out, 8, /*seed=*/1);
	std::vector<float> g_cpu(24, 0.f);
	diffsimp_backwardCpu(g_cpu.data(), g_out.data(), history, &mesh);

	const char* hist_path = "/tmp/diffsimp_pytorch_hist.bin";
	const char* gout_path = "/tmp/diffsimp_pytorch_gout.bin";
	const char* gin_path = "/tmp/diffsimp_pytorch_gin.bin";
	CHECK(diffsimp_historySave(history, hist_path) == 0);
	CHECK(writeFloatFile(gout_path, g_out.data(), g_out.size()));

	const char* dtype_flag = std::getenv("DIFFSIMP_PYTORCH_DTYPE");
	std::string cmd = "python3 research/diffsimp/tests/replay_history.py --history ";
	cmd += hist_path;
	cmd += " --gout ";
	cmd += gout_path;
	cmd += " --gin ";
	cmd += gin_path;
	if (dtype_flag && std::string(dtype_flag) == "float64")
		cmd += " --dtype float64";

	const int rc = std::system(cmd.c_str());
	CHECK(rc == 0);

	std::vector<float> g_replay;
	CHECK(readFloatFile(gin_path, g_replay, 24));

	const float tol = (dtype_flag && std::string(dtype_flag) == "float64") ? 1e-10f : 1e-5f;
	CHECK(relL2(g_cpu.data(), g_replay.data(), 24) < tol);

	diffsimp_historyDestroy(history);
}
