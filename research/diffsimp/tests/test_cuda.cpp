// SPDX-License-Identifier: MIT

#include "test_harness.h"
#include "diffsimp.h"
#include "../src/history_internal.h"

#include <cmath>
#include <cstdio>
#include <vector>

#if !defined(DIFFSIMP_CUDA)
#error "test_cuda.cpp is built only when DIFFSIMP_CUDA is defined"
#endif

static int cudaOrders()
{
	if (!diffsimp_cudaAvailable())
		return 0;
	return diffsimp_cudaEmulated() ? 3 : 1;
}

static const char* orderName(int order)
{
	if (order == 1)
		return "reverse";
	if (order == 2)
		return "shuffle";
	return "forward";
}

static void beginOrder(int order)
{
	if (!diffsimp_cudaEmulated())
		return;
	std::printf("  order %s\n", orderName(order));
	CHECK(diffsimp_cudaEmulateSetOrder(order) == 0);
}

static size_t uniqueVertices(const unsigned int* idx, size_t n, size_t vertex_count)
{
	std::vector<unsigned char> seen(vertex_count, 0);
	size_t u = 0;
	for (size_t i = 0; i < n; ++i)
	{
		if (idx[i] < vertex_count && !seen[idx[i]])
		{
			seen[idx[i]] = 1;
			u++;
		}
	}
	return u;
}

static void checkCollapse(const diffsimp_Collapse& a, const diffsimp_Collapse& b)
{
	CHECK(a.i == b.i);
	CHECK(a.j == b.j);
	CHECK(a.survivor == b.survivor);
	CHECK(a.removed == b.removed);
	CHECK(a.placement == b.placement);
	CHECK(a.clamp == b.clamp);
	CHECK(a.k_e == b.k_e);
}

static void checkHistory(const diffsimp_History* cpu, const diffsimp_History* gpu)
{
	CHECK(diffsimp_historyPassCount(cpu) == diffsimp_historyPassCount(gpu));
	CHECK(diffsimp_historyCollapseCount(cpu) == diffsimp_historyCollapseCount(gpu));
	CHECK(cpu->vertex_count == gpu->vertex_count);
	CHECK(cpu->eta == gpu->eta);
	CHECK(cpu->final_indices == gpu->final_indices);
	CHECK(cpu->passes.size() == gpu->passes.size());
	const size_t passes = cpu->passes.size() < gpu->passes.size() ? cpu->passes.size() : gpu->passes.size();
	for (size_t p = 0; p < passes; ++p)
	{
		const diffsimp_Pass& pc = cpu->passes[p];
		const diffsimp_Pass& pg = gpu->passes[p];
		CHECK(pc.mean_area == pg.mean_area);
		CHECK(pc.input_indices == pg.input_indices);
		CHECK(pc.end_indices == pg.end_indices);
		CHECK(pc.rounds.size() == pg.rounds.size());
		const size_t rounds = pc.rounds.size() < pg.rounds.size() ? pc.rounds.size() : pg.rounds.size();
		for (size_t r = 0; r < rounds; ++r)
		{
			CHECK(pc.rounds[r].collapses.size() == pg.rounds[r].collapses.size());
			const size_t n = pc.rounds[r].collapses.size() < pg.rounds[r].collapses.size() ? pc.rounds[r].collapses.size() : pg.rounds[r].collapses.size();
			for (size_t k = 0; k < n; ++k)
			{
				if (pc.rounds[r].collapses[k].i != pg.rounds[r].collapses[k].i ||
				    pc.rounds[r].collapses[k].survivor != pg.rounds[r].collapses[k].survivor ||
				    pc.rounds[r].collapses[k].placement != pg.rounds[r].collapses[k].placement ||
				    pc.rounds[r].collapses[k].clamp != pg.rounds[r].collapses[k].clamp ||
				    pc.rounds[r].collapses[k].k_e != pg.rounds[r].collapses[k].k_e)
					std::fprintf(stderr, "collapse mismatch pass %zu round %zu index %zu\n", p, r, k);
				checkCollapse(pc.rounds[r].collapses[k], pg.rounds[r].collapses[k]);
			}
		}
	}
}

static void checkMatch(
    const diffsimp_Mesh& mesh,
    const diffsimp_Config& config,
    const std::vector<float>& pos,
    int order)
{
	beginOrder(order);

	std::vector<unsigned int> dest_cpu(mesh.index_count), dest_gpu(mesh.index_count);
	std::vector<float> out_cpu(pos.size()), out_gpu(pos.size());
	diffsimp_History* hcpu = diffsimp_historyCreate();
	diffsimp_History* hgpu = diffsimp_historyCreate();
	const size_t ncpu = diffsimp_simplify(dest_cpu.data(), out_cpu.data(), hcpu, &mesh, &config);
	const size_t ngpu = diffsimp_simplifyCuda(dest_gpu.data(), out_gpu.data(), hgpu, &mesh, &config);
	CHECK(ncpu == ngpu);
	CHECK(ncpu % 3 == 0);
	CHECK(uniqueVertices(dest_cpu.data(), ncpu, mesh.vertex_count) == uniqueVertices(dest_gpu.data(), ngpu, mesh.vertex_count));
	for (size_t i = 0; i < ncpu; ++i)
		CHECK(dest_cpu[i] == dest_gpu[i]);
	for (size_t i = 0; i < pos.size(); ++i)
		CHECK_NEAR(out_cpu[i], out_gpu[i], 1e-5);
	checkHistory(hcpu, hgpu);

	std::vector<float> g_out(mesh.vertex_count * 3);
	for (size_t i = 0; i < g_out.size(); ++i)
		g_out[i] = 0.05f * float(int(i % 7) - 3);
	std::vector<float> g_cpu(g_out.size(), 0.f), g_gpu(g_out.size(), 0.f);
	diffsimp_backwardCpu(g_cpu.data(), g_out.data(), hcpu, &mesh);
	diffsimp_backwardCpu(g_gpu.data(), g_out.data(), hgpu, &mesh);
	const float rel = relL2(g_gpu.data(), g_cpu.data(), (int)g_cpu.size());
	if (!(rel < 1e-5f))
		std::fprintf(stderr, "backward relL2 %g\n", rel);
	CHECK(rel < 1e-5f);

	diffsimp_historyDestroy(hcpu);
	diffsimp_historyDestroy(hgpu);
}

static void cubeMesh(std::vector<float>& pos, std::vector<unsigned int>& idx)
{
	pos = {
	    -1.f, -1.f, -1.f, 1.f, -1.f, -1.f, 1.f, 1.f, -1.f, -1.f, 1.f, -1.f,
	    -1.f, -1.f, 1.f, 1.f, -1.f, 1.f, 1.f, 1.f, 1.f, -1.f, 1.f, 1.f,
	};
	idx = {
	    0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6,
	    0, 4, 5, 0, 5, 1, 2, 6, 7, 2, 7, 3,
	    0, 3, 7, 0, 7, 4, 1, 5, 6, 1, 6, 2,
	};
}

static void gridMesh(int cells, std::vector<float>& pos, std::vector<unsigned int>& idx)
{
	const int n = cells + 1;
	pos.resize(size_t(n * n * 3));
	for (int y = 0; y < n; ++y)
	{
		for (int x = 0; x < n; ++x)
		{
			const size_t v = size_t(y * n + x);
			pos[v * 3 + 0] = float(x) * 0.1f;
			pos[v * 3 + 1] = float(y) * 0.1f;
			pos[v * 3 + 2] = 0.02f * std::sin(float(x) * 0.35f) * std::cos(float(y) * 0.27f);
		}
	}
	idx.clear();
	idx.reserve(size_t(cells * cells * 6));
	for (int y = 0; y < cells; ++y)
	{
		for (int x = 0; x < cells; ++x)
		{
			const unsigned int a = (unsigned int)(y * n + x);
			const unsigned int b = a + 1u;
			const unsigned int c = a + (unsigned int)n;
			const unsigned int d = c + 1u;
			idx.push_back(a);
			idx.push_back(b);
			idx.push_back(d);
			idx.push_back(a);
			idx.push_back(d);
			idx.push_back(c);
		}
	}
}

static bool skipIfNoDevice()
{
	if (cudaOrders() > 0)
		return false;
	std::printf("SKIP (no CUDA device)\n");
	return true;
}

TEST(cuda_forward_matches_cpu_on_cube)
{
	if (skipIfNoDevice())
		return;

	std::vector<float> pos;
	std::vector<unsigned int> idx;
	cubeMesh(pos, idx);
	diffsimp_Mesh mesh = {};
	mesh.indices = idx.data();
	mesh.index_count = idx.size();
	mesh.vertex_positions = pos.data();
	mesh.vertex_count = 8;
	mesh.vertex_positions_stride = 12;
	diffsimp_Config config = diffsimp_defaultConfig(4);

	const int orders = cudaOrders();
	for (int order = 0; order < orders; ++order)
		checkMatch(mesh, config, pos, order);
}

TEST(cuda_forward_respects_locks)
{
	if (skipIfNoDevice())
		return;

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
	diffsimp_Config config = diffsimp_defaultConfig(2);

	const int orders = cudaOrders();
	for (int order = 0; order < orders; ++order)
	{
		beginOrder(order);
		std::vector<unsigned int> dest_cpu(6), dest_gpu(6);
		std::vector<float> out_cpu(12), out_gpu(12);
		diffsimp_History* hcpu = diffsimp_historyCreate();
		diffsimp_History* hgpu = diffsimp_historyCreate();
		const size_t ncpu = diffsimp_simplify(dest_cpu.data(), out_cpu.data(), hcpu, &mesh, &config);
		const size_t n = diffsimp_simplifyCuda(dest_gpu.data(), out_gpu.data(), hgpu, &mesh, &config);
		CHECK(n == ncpu);
		CHECK(n > 0);
		CHECK_NEAR(out_gpu[0], 0.f, 1e-8);
		CHECK_NEAR(out_gpu[3], 1.f, 1e-8);
		bool saw0 = false, saw1 = false;
		for (size_t i = 0; i < n; ++i)
		{
			CHECK(dest_gpu[i] == dest_cpu[i]);
			if (dest_gpu[i] == 0)
				saw0 = true;
			if (dest_gpu[i] == 1)
				saw1 = true;
		}
		CHECK(saw0 && saw1);
		for (size_t i = 0; i < pos.size(); ++i)
			CHECK_NEAR(out_cpu[i], out_gpu[i], 1e-5);
		checkHistory(hcpu, hgpu);
		diffsimp_historyDestroy(hcpu);
		diffsimp_historyDestroy(hgpu);
	}
}

TEST(cuda_forward_matches_cpu_on_grid)
{
	if (skipIfNoDevice())
		return;

	std::vector<float> pos;
	std::vector<unsigned int> idx;
	gridMesh(30, pos, idx);
	diffsimp_Mesh mesh = {};
	mesh.indices = idx.data();
	mesh.index_count = idx.size();
	mesh.vertex_positions = pos.data();
	mesh.vertex_count = pos.size() / 3;
	mesh.vertex_positions_stride = 12;

	diffsimp_Config config = diffsimp_defaultConfig(mesh.vertex_count / 2);
	config.tau1 = 1.0e-8f;

	const int orders = cudaOrders();
	for (int order = 0; order < orders; ++order)
	{
		beginOrder(order);
		std::vector<unsigned int> dest_cpu(mesh.index_count), dest_gpu(mesh.index_count);
		std::vector<float> out_cpu(pos.size()), out_gpu(pos.size());
		diffsimp_History* hcpu = diffsimp_historyCreate();
		diffsimp_History* hgpu = diffsimp_historyCreate();
		const size_t ncpu = diffsimp_simplify(dest_cpu.data(), out_cpu.data(), hcpu, &mesh, &config);
		const size_t ngpu = diffsimp_simplifyCuda(dest_gpu.data(), out_gpu.data(), hgpu, &mesh, &config);
		CHECK(ncpu == ngpu);
		CHECK(uniqueVertices(dest_cpu.data(), ncpu, mesh.vertex_count) == uniqueVertices(dest_gpu.data(), ngpu, mesh.vertex_count));
		CHECK(diffsimp_historyPassCount(hcpu) >= 2);
		size_t rounds = 0;
		for (size_t p = 0; p < hcpu->passes.size(); ++p)
			rounds += hcpu->passes[p].rounds.size();
		CHECK(rounds >= 2);
		for (size_t i = 0; i < ncpu; ++i)
			CHECK(dest_cpu[i] == dest_gpu[i]);
		for (size_t i = 0; i < pos.size(); ++i)
			CHECK_NEAR(out_cpu[i], out_gpu[i], 1e-5);
		checkHistory(hcpu, hgpu);

		std::vector<float> g_out(mesh.vertex_count * 3);
		for (size_t i = 0; i < g_out.size(); ++i)
			g_out[i] = 0.02f * float(int(i % 5) - 2);
		std::vector<float> g_cpu(g_out.size(), 0.f), g_gpu(g_out.size(), 0.f);
		diffsimp_backwardCpu(g_cpu.data(), g_out.data(), hcpu, &mesh);
		diffsimp_backwardCpu(g_gpu.data(), g_out.data(), hgpu, &mesh);
		const float rel = relL2(g_gpu.data(), g_cpu.data(), (int)g_cpu.size());
		if (!(rel < 1e-5f))
			std::fprintf(stderr, "grid backward relL2 %g\n", rel);
		CHECK(rel < 1e-5f);

		diffsimp_historyDestroy(hcpu);
		diffsimp_historyDestroy(hgpu);
	}
}

TEST(cuda_forward_matches_cpu_on_index_budget)
{
	if (skipIfNoDevice())
		return;

	std::vector<float> pos;
	std::vector<unsigned int> idx;
	cubeMesh(pos, idx);
	diffsimp_Mesh mesh = {};
	mesh.indices = idx.data();
	mesh.index_count = idx.size();
	mesh.vertex_positions = pos.data();
	mesh.vertex_count = 8;
	mesh.vertex_positions_stride = 12;
	diffsimp_Config config = diffsimp_defaultConfig(3);
	config.target_index_count = 18;

	const int orders = cudaOrders();
	for (int order = 0; order < orders; ++order)
		checkMatch(mesh, config, pos, order);
}

// Fixed-seed linear loss. Values sit in [-1, 1) and do not depend on thread order.
static void fillSeededGrad(std::vector<float>& g, unsigned seed)
{
	unsigned rng = seed;
	for (size_t i = 0; i < g.size(); ++i)
	{
		rng = rng * 1664525u + 1013904223u;
		g[i] = float(int(rng % 2001u) - 1000) * 0.001f;
	}
}

static void checkCudaBackward(
    const diffsimp_Mesh& mesh,
    const diffsimp_History* history,
    const std::vector<float>& g_out,
    int order,
    std::vector<float>* gpu_out)
{
	beginOrder(order);
	std::vector<float> g_cpu(g_out.size(), 0.f), g_gpu(g_out.size(), 0.f);
	diffsimp_backwardCpu(g_cpu.data(), g_out.data(), history, &mesh);
	diffsimp_backwardCuda(g_gpu.data(), g_out.data(), history, &mesh);
	const float rel = relL2(g_gpu.data(), g_cpu.data(), (int)g_cpu.size());
	if (!(rel < 1e-5f))
	{
		float max_abs = 0.f;
		for (size_t i = 0; i < g_cpu.size(); ++i)
		{
			const float d = std::fabs(g_gpu[i] - g_cpu[i]);
			if (d > max_abs)
				max_abs = d;
		}
		std::fprintf(stderr, "cuda backward relL2 %g maxAbs %g\n", rel, max_abs);
	}
	CHECK(rel < 1e-5f);
	if (gpu_out)
		*gpu_out = std::move(g_gpu);
}

static void checkBackwardOrders(
    const diffsimp_Mesh& mesh,
    const diffsimp_History* history,
    const std::vector<float>& g_out)
{
	std::vector<float> first;
	const int orders = cudaOrders();
	for (int order = 0; order < orders; ++order)
	{
		std::vector<float> got;
		checkCudaBackward(mesh, history, g_out, order, &got);
		if (order == 0)
		{
			first = std::move(got);
			continue;
		}
		CHECK(got.size() == first.size());
		for (size_t i = 0; i < got.size() && i < first.size(); ++i)
			CHECK(got[i] == first[i]);
	}
}

TEST(cuda_backward_matches_cpu_on_cube)
{
	if (skipIfNoDevice())
		return;

	std::vector<float> pos;
	std::vector<unsigned int> idx;
	cubeMesh(pos, idx);
	diffsimp_Mesh mesh = {};
	mesh.indices = idx.data();
	mesh.index_count = idx.size();
	mesh.vertex_positions = pos.data();
	mesh.vertex_count = 8;
	mesh.vertex_positions_stride = 12;
	diffsimp_Config config = diffsimp_defaultConfig(4);
	std::vector<unsigned int> dest(idx.size());
	std::vector<float> out(pos.size());
	diffsimp_History* history = diffsimp_historyCreate();
	diffsimp_simplify(dest.data(), out.data(), history, &mesh, &config);

	std::vector<float> g_out(8 * 3);
	for (size_t i = 0; i < g_out.size(); ++i)
		g_out[i] = float(((int)i % 7) - 3) * 0.1f;
	checkBackwardOrders(mesh, history, g_out);
	diffsimp_historyDestroy(history);
}

TEST(cuda_backward_matches_cpu_on_grid)
{
	if (skipIfNoDevice())
		return;

	std::vector<float> pos;
	std::vector<unsigned int> idx;
	gridMesh(30, pos, idx);
	diffsimp_Mesh mesh = {};
	mesh.indices = idx.data();
	mesh.index_count = idx.size();
	mesh.vertex_positions = pos.data();
	mesh.vertex_count = pos.size() / 3;
	mesh.vertex_positions_stride = 12;

	diffsimp_Config config = diffsimp_defaultConfig(mesh.vertex_count / 2);
	config.tau1 = 1.0e-8f;

	std::vector<float> g_out(mesh.vertex_count * 3);
	fillSeededGrad(g_out, 0xD1FF0012u);

	diffsimp_History* hcpu = diffsimp_historyCreate();
	std::vector<unsigned int> dest(mesh.index_count);
	std::vector<float> out(pos.size());
	diffsimp_simplify(dest.data(), out.data(), hcpu, &mesh, &config);
	CHECK(diffsimp_historyPassCount(hcpu) >= 2);
	std::printf("  cpu history\n");
	checkBackwardOrders(mesh, hcpu, g_out);

	std::printf("  cuda history\n");
	const int orders = cudaOrders();
	for (int order = 0; order < orders; ++order)
	{
		beginOrder(order);
		diffsimp_History* hgpu = diffsimp_historyCreate();
		std::vector<unsigned int> dest_gpu(mesh.index_count);
		std::vector<float> out_gpu(pos.size());
		diffsimp_simplifyCuda(dest_gpu.data(), out_gpu.data(), hgpu, &mesh, &config);
		std::vector<float> g_cpu(g_out.size(), 0.f), g_gpu(g_out.size(), 0.f);
		diffsimp_backwardCpu(g_cpu.data(), g_out.data(), hgpu, &mesh);
		diffsimp_backwardCuda(g_gpu.data(), g_out.data(), hgpu, &mesh);
		const float rel = relL2(g_gpu.data(), g_cpu.data(), (int)g_cpu.size());
		if (!(rel < 1e-5f))
			std::fprintf(stderr, "grid cuda-history backward relL2 %g\n", rel);
		CHECK(rel < 1e-5f);
		diffsimp_historyDestroy(hgpu);
	}

	diffsimp_historyDestroy(hcpu);
}

TEST(cuda_backward_matches_cpu_with_locks)
{
	if (skipIfNoDevice())
		return;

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
	diffsimp_Config config = diffsimp_defaultConfig(2);

	diffsimp_History* history = diffsimp_historyCreate();
	std::vector<unsigned int> dest(6);
	std::vector<float> out(12);
	const size_t n = diffsimp_simplify(dest.data(), out.data(), history, &mesh, &config);
	CHECK(n > 0);
	CHECK(diffsimp_historyCollapseCount(history) > 0);

	std::vector<float> g_out(12);
	for (size_t i = 0; i < g_out.size(); ++i)
		g_out[i] = float(((int)i % 5) - 2) * 0.25f;
	std::printf("  cpu history\n");
	checkBackwardOrders(mesh, history, g_out);

	std::printf("  cuda history\n");
	const int orders = cudaOrders();
	for (int order = 0; order < orders; ++order)
	{
		beginOrder(order);
		diffsimp_History* hgpu = diffsimp_historyCreate();
		std::vector<unsigned int> dest_gpu(6);
		std::vector<float> out_gpu(12);
		diffsimp_simplifyCuda(dest_gpu.data(), out_gpu.data(), hgpu, &mesh, &config);
		std::vector<float> g_cpu(g_out.size(), 0.f), g_gpu(g_out.size(), 0.f);
		diffsimp_backwardCpu(g_cpu.data(), g_out.data(), hgpu, &mesh);
		diffsimp_backwardCuda(g_gpu.data(), g_out.data(), hgpu, &mesh);
		const float rel = relL2(g_gpu.data(), g_cpu.data(), (int)g_cpu.size());
		if (!(rel < 1e-5f))
			std::fprintf(stderr, "lock cuda-history backward relL2 %g\n", rel);
		CHECK(rel < 1e-5f);
		diffsimp_historyDestroy(hgpu);
	}

	diffsimp_historyDestroy(history);
}

TEST(cuda_matches_cpu_on_locked_pinch_and_cost_order)
{
	if (skipIfNoDevice())
		return;

	// Simultaneous-round locked apex pinch
	{
		std::vector<float> pos = {
		    0.f, 0.f, 0.f,
		    1.f, 0.f, 0.f,
		    0.f, 1.f, 0.f,
		    -1.f, 0.f, 0.f,
		    0.f, -1.f, 0.f,
		};
		std::vector<unsigned int> idx = {0, 1, 2, 0, 3, 4};
		unsigned char locks[5] = {1, 0, 0, 0, 0};
		diffsimp_Mesh mesh = {};
		mesh.indices = idx.data();
		mesh.index_count = idx.size();
		mesh.vertex_positions = pos.data();
		mesh.vertex_count = 5;
		mesh.vertex_positions_stride = 12;
		mesh.vertex_lock = locks;
		diffsimp_Config config = diffsimp_defaultConfig(1);
		for (int order = 0; order < cudaOrders(); ++order)
			checkMatch(mesh, config, pos, order);
	}

	// Mid-round cost-ordered index budget stop (cube 0..7 + flat quad 8..11)
	{
		std::vector<float> pos = {
		    -1.f, -1.f, -1.f,  1.f, -1.f, -1.f,  1.f, 1.f, -1.f,  -1.f, 1.f, -1.f,
		    -1.f, -1.f,  1.f,  1.f, -1.f,  1.f,  1.f, 1.f,  1.f,  -1.f, 1.f,  1.f,
		    10.f, 0.f, 0.f,   11.f, 0.f, 0.f,   10.f, 1.f, 0.f,   11.f, 1.f, 0.f,
		};
		std::vector<unsigned int> idx = {
		    0, 1, 2,  0, 2, 3,  4, 6, 5,  4, 7, 6,
		    0, 4, 5,  0, 5, 1,  2, 6, 7,  2, 7, 3,
		    0, 3, 7,  0, 7, 4,  1, 5, 6,  1, 6, 2,
		    8, 9, 10,  9, 11, 10,
		};
		diffsimp_Mesh mesh = {};
		mesh.indices = idx.data();
		mesh.index_count = idx.size();
		mesh.vertex_positions = pos.data();
		mesh.vertex_count = 12;
		mesh.vertex_positions_stride = 12;
		diffsimp_Config config = diffsimp_defaultConfig(0);
		config.target_index_count = 36;
		config.tau1 = 1e6f;
		for (int order = 0; order < cudaOrders(); ++order)
			checkMatch(mesh, config, pos, order);
	}

	// Short-mesh fallback with non-zero vertex indices
	{
		std::vector<float> pos = {
		    9.f, 9.f, 9.f, 8.f, 8.f, 8.f, 7.f, 7.f, 7.f,
		    1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 1.f, 6.f, 3.f,
		};
		std::vector<unsigned int> idx = {0, 0, 1, 3, 4, 5};
		diffsimp_Mesh mesh = {};
		mesh.indices = idx.data();
		mesh.index_count = idx.size();
		mesh.vertex_positions = pos.data();
		mesh.vertex_count = 6;
		mesh.vertex_positions_stride = 12;
		diffsimp_Config config = diffsimp_defaultConfig(1);
		for (int order = 0; order < cudaOrders(); ++order)
			checkMatch(mesh, config, pos, order);
	}
}

TEST(cuda_backward_respects_custom_eta)
{
	if (skipIfNoDevice())
		return;

	std::vector<float> pos = {
	    0.f, 0.f, 0.f,
	    1.f, 0.f, 0.f,
	    0.2f, 1.f, 0.1f,
	    0.3f, 0.3f, 1.f,
	};
	std::vector<unsigned int> idx = {0, 1, 2, 0, 1, 3, 1, 2, 3, 2, 0, 3};
	diffsimp_Mesh mesh = {};
	mesh.indices = idx.data();
	mesh.index_count = idx.size();
	mesh.vertex_positions = pos.data();
	mesh.vertex_count = 4;
	mesh.vertex_positions_stride = 12;
	diffsimp_Config config = diffsimp_defaultConfig(3);
	config.eta = 0.25f;

	for (int order = 0; order < cudaOrders(); ++order)
		checkMatch(mesh, config, pos, order);

	diffsimp_History* history = diffsimp_historyCreate();
	std::vector<unsigned int> dest(idx.size());
	std::vector<float> out(pos.size());
	diffsimp_simplify(dest.data(), out.data(), history, &mesh, &config);

	std::vector<float> g_out(pos.size());
	for (size_t i = 0; i < g_out.size(); ++i)
		g_out[i] = float(((int)i % 5) - 2) * 0.2f;
	checkBackwardOrders(mesh, history, g_out);
	diffsimp_historyDestroy(history);
}

TEST(cuda_workspace_reuse_across_sizes)
{
	if (skipIfNoDevice())
		return;

	// Run large -> small -> larger meshes sequentially on the same thread-local
	// ForwardWorkspace / BackwardWorkspace, including index-only budget path.
	std::vector<float> p_big, p_cube, p_med;
	std::vector<unsigned int> i_big, i_cube, i_med;
	gridMesh(24, p_big, i_big);
	cubeMesh(p_cube, i_cube);
	gridMesh(12, p_med, i_med);

	const int orders = cudaOrders();
	for (int order = 0; order < orders; ++order)
	{
		{
			diffsimp_Mesh m = {i_big.data(), i_big.size(), p_big.data(), p_big.size() / 3, 12, 0};
			diffsimp_Config c = diffsimp_defaultConfig(m.vertex_count / 2);
			c.tau1 = 1e-8f;
			checkMatch(m, c, p_big, order);
		}
		{
			diffsimp_Mesh m = {i_cube.data(), i_cube.size(), p_cube.data(), 8, 12, 0};
			diffsimp_Config c = diffsimp_defaultConfig(0);
			c.target_index_count = 18;
			checkMatch(m, c, p_cube, order);
		}
		{
			diffsimp_Mesh m = {i_med.data(), i_med.size(), p_med.data(), p_med.size() / 3, 12, 0};
			diffsimp_Config c = diffsimp_defaultConfig(0);
			c.target_index_count = i_med.size() / 2;
			c.tau1 = 1e-8f;
			checkMatch(m, c, p_med, order);
		}
	}
}

TEST(cuda_backward_matches_cpu_on_compact_history)
{
	if (skipIfNoDevice())
		return;

	// Embed a 4-vertex tetrahedron at sparse global indices inside a 20-vertex mesh
	// and populate compact_l2g / compact_passes to verify the sparse CUDA backward path.
	const size_t global_n = 20;
	std::vector<float> pos(global_n * 3, 0.f);
	const unsigned int map[4] = {2u, 7u, 13u, 18u};
	const float local_pos[12] = {
	    0.f, 0.f, 0.f,
	    1.f, 0.f, 0.f,
	    0.2f, 1.f, 0.1f,
	    0.3f, 0.3f, 1.f,
	};
	for (int k = 0; k < 4; ++k)
	{
		pos[map[k] * 3 + 0] = local_pos[k * 3 + 0];
		pos[map[k] * 3 + 1] = local_pos[k * 3 + 1];
		pos[map[k] * 3 + 2] = local_pos[k * 3 + 2];
	}
	std::vector<unsigned int> local_idx = {0, 1, 2, 0, 1, 3, 1, 2, 3, 2, 0, 3};
	std::vector<unsigned int> global_idx = {
	    map[0], map[1], map[2],
	    map[0], map[1], map[3],
	    map[1], map[2], map[3],
	    map[2], map[0], map[3],
	};

	diffsimp_Mesh local_mesh = {local_idx.data(), local_idx.size(), local_pos, 4, 12, 0};
	diffsimp_Config cfg = diffsimp_defaultConfig(3);
	std::vector<unsigned int> dest_local(local_idx.size());
	std::vector<float> out_local(12);
	diffsimp_History* hlocal = diffsimp_historyCreate();
	diffsimp_simplify(dest_local.data(), out_local.data(), hlocal, &local_mesh, &cfg);

	diffsimp_Mesh global_mesh = {global_idx.data(), global_idx.size(), pos.data(), global_n, 12, 0};
	std::vector<unsigned int> dest_global(global_idx.size());
	std::vector<float> out_global(global_n * 3);
	diffsimp_History* hcompact = diffsimp_historyCreate();
	diffsimp_simplify(dest_global.data(), out_global.data(), hcompact, &global_mesh, &cfg);

	hcompact->compact_l2g.assign(map, map + 4);
	hcompact->compact_original_indices = local_idx;
	hcompact->compact_passes = hlocal->passes;
	CHECK(hcompact->compact_passes.size() == hcompact->passes.size());

	std::vector<float> g_out(global_n * 3);
	fillSeededGrad(g_out, 0xC0FAC7u);

	checkBackwardOrders(global_mesh, hcompact, g_out);

	diffsimp_historyDestroy(hlocal);
	diffsimp_historyDestroy(hcompact);
}
