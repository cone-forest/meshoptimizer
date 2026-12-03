#include "test_harness.h"
#include "diffsimp.h"
#include "../src/forward.h"
#include <vector>
#include <cstdlib>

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
