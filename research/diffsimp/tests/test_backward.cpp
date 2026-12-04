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

// 14×14 rippled grid. Task 18 reported an O(1) (~7) miss on a removed-vertex
// component of diffsimp_backwardCpu versus a replay finite difference.
// That miss is the step, not the VJP: replay stores float positions, and the
// float32 ulp of a coordinate ~14 is ~1e-6. A central step of 1e-7 does not
// round-trip, so the secant is noise (max |analytic-fd| about 7–9 on a removed
// vertex). eps=1e-3 sits above that ulp and inside the linear range.
TEST(backward_14x14_replay_fd_matches_within_budget)
{
	const int N = 14;
	std::vector<float> pos;
	std::vector<unsigned int> idx;
	pos.reserve(size_t(N + 1) * size_t(N + 1) * 3);
	for (int y = 0; y <= N; ++y)
		for (int x = 0; x <= N; ++x)
		{
			const size_t v = pos.size() / 3;
			pos.push_back(float(x));
			pos.push_back(float(y));
			pos.push_back(0.07f * float((v * 3) % 5));
		}
	for (int y = 0; y < N; ++y)
		for (int x = 0; x < N; ++x)
		{
			unsigned int a = unsigned(y * (N + 1) + x);
			unsigned int b = a + 1;
			unsigned int c = a + unsigned(N + 1);
			unsigned int d = c + 1;
			idx.push_back(a);
			idx.push_back(b);
			idx.push_back(d);
			idx.push_back(a);
			idx.push_back(d);
			idx.push_back(c);
		}

	const size_t nv = pos.size() / 3;
	diffsimp_Mesh mesh = {};
	mesh.indices = idx.data();
	mesh.index_count = idx.size();
	mesh.vertex_positions = pos.data();
	mesh.vertex_count = nv;
	mesh.vertex_positions_stride = 12;
	diffsimp_History* history = diffsimp_historyCreate();
	diffsimp_Config config = diffsimp_defaultConfig(nv / 4);
	std::vector<unsigned int> dest(idx.size());
	std::vector<float> out(pos.size());
	const size_t nout = diffsimp_simplify(dest.data(), out.data(), history, &mesh, &config);
	CHECK(nout > 0);
	CHECK(diffsimp_historyCollapseCount(history) > 0);

	std::vector<unsigned char> live(nv, 0);
	for (size_t i = 0; i < nout; ++i)
		if (dest[i] < nv)
			live[dest[i]] = 1;
	int removed = 0;
	for (size_t v = 0; v < nv; ++v)
		removed += live[v] ? 0 : 1;
	CHECK(removed > 0);

	std::vector<float> g_out;
	randomLinearLoss(g_out, nv, /*seed=*/1);
	std::vector<float> g_in(nv * 3, 0.f);
	diffsimp_backwardCpu(g_in.data(), g_out.data(), history, &mesh);

	const double eps = 1e-3;
	std::vector<double> fd(nv * 3, 0.0);
	for (size_t k = 0; k < pos.size(); ++k)
	{
		std::vector<float> pos_p = pos, pos_m = pos;
		pos_p[k] = float(double(pos[k]) + eps);
		pos_m[k] = float(double(pos[k]) - eps);
		std::vector<float> out_p(pos.size()), out_m(pos.size());
		diffsimp_Mesh mesh_p = mesh;
		mesh_p.vertex_positions = pos_p.data();
		diffsimp_Mesh mesh_m = mesh;
		mesh_m.vertex_positions = pos_m.data();
		diffsimp_replayForward(out_p.data(), NULL, NULL, history, &mesh_p);
		diffsimp_replayForward(out_m.data(), NULL, NULL, history, &mesh_m);
		double lp = 0.0, lm = 0.0;
		for (size_t i = 0; i < nv * 3; ++i)
		{
			lp += double(g_out[i]) * double(out_p[i]);
			lm += double(g_out[i]) * double(out_m[i]);
		}
		fd[k] = (lp - lm) / (2.0 * eps);
	}

	double num = 0.0, den = 0.0, max_abs = 0.0, max_removed = 0.0;
	for (size_t i = 0; i < g_in.size(); ++i)
	{
		const double d = double(g_in[i]) - fd[i];
		num += d * d;
		den += fd[i] * fd[i];
		const double ad = std::fabs(d);
		if (ad > max_abs)
			max_abs = ad;
		if (!live[i / 3] && ad > max_removed)
			max_removed = ad;
	}
	const float rel = den == 0.0 ? float(std::sqrt(num)) : float(std::sqrt(num / den));
	CHECK(rel < 5e-3f);
	// An unexplained O(1) component miss must fail even if it hides in relL2.
	CHECK(max_abs < 0.05);
	CHECK(max_removed < 0.05);

	diffsimp_historyDestroy(history);
}

TEST(backward_respects_custom_eta_and_history_roundtrip)
{
	// Non-planar tetrahedron with large custom eta so regularized QEM placement
	// and VJP depend strongly on eta.
	std::vector<float> pos = {
	    0.f, 0.f, 0.f,
	    1.f, 0.f, 0.f,
	    0.2f, 1.f, 0.1f,
	    0.3f, 0.3f, 1.f,
	};
	std::vector<unsigned int> idx = {
	    0, 1, 2,
	    0, 1, 3,
	    1, 2, 3,
	    2, 0, 3,
	};
	diffsimp_Mesh mesh = {};
	mesh.indices = idx.data();
	mesh.index_count = idx.size();
	mesh.vertex_positions = pos.data();
	mesh.vertex_count = 4;
	mesh.vertex_positions_stride = 12;

	diffsimp_Config config = diffsimp_defaultConfig(3);
	config.eta = 0.25f;

	std::vector<unsigned int> dest(idx.size());
	std::vector<float> out(pos.size());
	diffsimp_History* history = diffsimp_historyCreate();
	size_t n = diffsimp_simplify(dest.data(), out.data(), history, &mesh, &config);
	CHECK(n >= 3);
	CHECK(diffsimp_historyCollapseCount(history) >= 1);
	CHECK_NEAR(history->eta, 0.25f, 1e-8);

	// Verify replay matches forward with custom eta.
	std::vector<float> replay_out(pos.size());
	diffsimp_replayForward(replay_out.data(), NULL, NULL, history, &mesh);
	for (size_t i = 0; i < pos.size(); ++i)
		CHECK_NEAR(replay_out[i], out[i], 1e-5);

	// Verify backward matches finite differences with custom eta.
	std::vector<float> g_out;
	randomLinearLoss(g_out, 4, /*seed=*/42);
	std::vector<float> g_in(pos.size(), 0.f);
	diffsimp_backwardCpu(g_in.data(), g_out.data(), history, &mesh);

	const double eps = 1e-4;
	std::vector<double> fd(pos.size(), 0.0);
	for (size_t k = 0; k < pos.size(); ++k)
	{
		std::vector<float> pos_p = pos, pos_m = pos;
		pos_p[k] = float(double(pos[k]) + eps);
		pos_m[k] = float(double(pos[k]) - eps);
		std::vector<float> out_p(pos.size()), out_m(pos.size());
		diffsimp_Mesh mp = mesh, mm = mesh;
		mp.vertex_positions = pos_p.data();
		mm.vertex_positions = pos_m.data();
		diffsimp_replayForward(out_p.data(), NULL, NULL, history, &mp);
		diffsimp_replayForward(out_m.data(), NULL, NULL, history, &mm);
		double lp = 0.0, lm = 0.0;
		for (size_t i = 0; i < pos.size(); ++i)
		{
			lp += double(g_out[i]) * double(out_p[i]);
			lm += double(g_out[i]) * double(out_m[i]);
		}
		fd[k] = (lp - lm) / (2.0 * eps);
	}

	double num = 0.0, den = 0.0;
	for (size_t i = 0; i < pos.size(); ++i)
	{
		double d = double(g_in[i]) - fd[i];
		num += d * d;
		den += fd[i] * fd[i];
	}
	CHECK(den > 0.0);
	CHECK(std::sqrt(num / den) < 1e-3);

	// Save/load roundtrip preserves custom eta and yields identical backward gradient.
	const char* path = "/tmp/diffsimp_test_custom_eta.dshist";
	CHECK(diffsimp_historySave(history, path) == 0);
	diffsimp_History* loaded = diffsimp_historyLoad(path);
	CHECK(loaded != NULL);
	if (loaded)
	{
		CHECK_NEAR(loaded->eta, 0.25f, 1e-8);
		std::vector<float> g_loaded(pos.size(), 0.f);
		diffsimp_backwardCpu(g_loaded.data(), g_out.data(), loaded, &mesh);
		for (size_t i = 0; i < pos.size(); ++i)
			CHECK_NEAR(g_loaded[i], g_in[i], 1e-6);
		diffsimp_historyDestroy(loaded);
	}
	std::remove(path);
	diffsimp_historyDestroy(history);
}
