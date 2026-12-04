// SPDX-License-Identifier: MIT
// Factorized backward (Sec. 4.3, Appendix B.3–B.4).
//
// Host, the same reconstruction diffsimp_backwardCpu uses:
//   diffsimp_replayCollect rebuilds each collapse's v_i, v_j, Q_i, Q_j and v_e.
//   Passes and rounds are walked in reverse. Branch, clamp and k_e stay on the
//   recorded collapse. η is the paper default (histories do not store it). ā is
//   the stored pass mean area and is not differentiated.
//
// Device:
//   initTerminalGrad copies g_out into g_v and clears g_Q (10 floats, quadric layout).
//   placementVjp is one thread per collapse (S8–S13). Round endpoints are disjoint,
//   so g_v and g_Q need no atomics. G_e is added into both endpoints' g_Q.
//   accumulateFaceQuadricGrad writes g_Kf = g_Qi + g_Qj + g_Qk (eq. 8).
//   faceQuadricVjp applies S15–S17 and stores the three corner gradients.
//   gatherFacePositionGrad adds those gradients per vertex in ascending face order.
//   A float atomicAdd would make that sum depend on thread order, so the gather is
//   used instead. g_Q is cleared at each pass: quadrics do not carry across passes,
//   while g_v does.

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

#include "../forward.h"
#include "../history_internal.h"

#include "kernels.cuh"

static_assert(sizeof(diffsimp_Quadric) == sizeof(float) * 10, "quadric is 10 floats");

#define DIFFSIMP_LAUNCH_1D(kernel, count, ...) \
	do \
	{ \
		const unsigned int diffsimp_n_ = (unsigned int)(count); \
		if (diffsimp_n_ > 0u) \
		{ \
			const unsigned int diffsimp_block_ = 128u; \
			const unsigned int diffsimp_grid_ = (diffsimp_n_ + diffsimp_block_ - 1u) / diffsimp_block_; \
			DIFFSIMP_LAUNCH(kernel, diffsimp_grid_, diffsimp_block_, __VA_ARGS__); \
		} \
	} while (0)

struct diffsimp_BackwardCollapse
{
	unsigned int i;
	unsigned int j;
	unsigned int survivor;
	unsigned int removed;
	unsigned char placement;
	unsigned char clamp;
	unsigned char k_e;
	unsigned char pad;
	float vi[3];
	float vj[3];
	float ve[3];
	diffsimp_Quadric Qi;
	diffsimp_Quadric Qj;
};

struct diffsimp_FaceRef
{
	unsigned int face;
	unsigned int corner;
};

__global__ void diffsimp_initTerminalGrad(
    float* g_v,
    diffsimp_Quadric* g_Q,
    const float* g_out,
    unsigned int vertex_count)
{
	const unsigned int v = blockIdx.x * blockDim.x + threadIdx.x;
	if (v >= vertex_count)
		return;
	g_v[3u * v + 0u] = g_out[3u * v + 0u];
	g_v[3u * v + 1u] = g_out[3u * v + 1u];
	g_v[3u * v + 2u] = g_out[3u * v + 2u];
	diffsimp_q_zero(&g_Q[v]);
}

__global__ void diffsimp_zeroQuadricGrad(diffsimp_Quadric* g_Q, unsigned int vertex_count)
{
	const unsigned int v = blockIdx.x * blockDim.x + threadIdx.x;
	if (v >= vertex_count)
		return;
	diffsimp_q_zero(&g_Q[v]);
}

__global__ void diffsimp_placementVjp(
    float* g_v,
    diffsimp_Quadric* g_Q,
    const diffsimp_BackwardCollapse* jobs,
    unsigned int job_count,
    unsigned int vertex_count,
    float eta)
{
	const unsigned int e = blockIdx.x * blockDim.x + threadIdx.x;
	if (e >= job_count)
		return;

	const diffsimp_BackwardCollapse job = jobs[e];
	if (job.i >= vertex_count || job.j >= vertex_count || job.survivor >= vertex_count || job.removed >= vertex_count)
		return;

	const float g_ve[3] = {
	    g_v[3u * job.survivor + 0u],
	    g_v[3u * job.survivor + 1u],
	    g_v[3u * job.survivor + 2u]};
	const float g_removed[3] = {
	    g_v[3u * job.removed + 0u],
	    g_v[3u * job.removed + 1u],
	    g_v[3u * job.removed + 2u]};

	diffsimp_DeviceVjp vjp;
	diffsimp_place_edge_vjp(
	    &vjp,
	    g_ve,
	    job.vi,
	    job.vj,
	    &job.Qi,
	    &job.Qj,
	    job.ve,
	    job.placement,
	    job.clamp,
	    job.k_e,
	    eta);

	// eq. 7. Read g_Qe before either endpoint is overwritten.
	diffsimp_Quadric g_endpoint = g_Q[job.survivor];
	diffsimp_q_add_G(&g_endpoint, vjp.G_A, vjp.G_b);
	g_Q[job.i] = g_endpoint;
	g_Q[job.j] = g_endpoint;

	// g_ve is consumed by the placement VJP. The removed vertex keeps its
	// pre-collapse position, so that identity gradient is added back.
	float g_i0 = vjp.g_vi[0];
	float g_i1 = vjp.g_vi[1];
	float g_i2 = vjp.g_vi[2];
	float g_j0 = vjp.g_vj[0];
	float g_j1 = vjp.g_vj[1];
	float g_j2 = vjp.g_vj[2];
	if (job.removed == job.i)
	{
		g_i0 += g_removed[0];
		g_i1 += g_removed[1];
		g_i2 += g_removed[2];
	}
	else
	{
		g_j0 += g_removed[0];
		g_j1 += g_removed[1];
		g_j2 += g_removed[2];
	}
	g_v[3u * job.i + 0u] = g_i0;
	g_v[3u * job.i + 1u] = g_i1;
	g_v[3u * job.i + 2u] = g_i2;
	g_v[3u * job.j + 0u] = g_j0;
	g_v[3u * job.j + 1u] = g_j1;
	g_v[3u * job.j + 2u] = g_j2;
}

__global__ void diffsimp_accumulateFaceQuadricGrad(
    const unsigned int* indices,
    const diffsimp_Quadric* g_Q,
    unsigned int face_count,
    unsigned int vertex_count,
    diffsimp_Quadric* g_Kf)
{
	const unsigned int f = blockIdx.x * blockDim.x + threadIdx.x;
	if (f >= face_count)
		return;

	const unsigned int i = indices[f * 3u + 0u];
	const unsigned int j = indices[f * 3u + 1u];
	const unsigned int k = indices[f * 3u + 2u];
	diffsimp_Quadric acc;
	diffsimp_q_zero(&acc);
	if (i < vertex_count && j < vertex_count && k < vertex_count)
	{
		diffsimp_q_add(&acc, &g_Q[i]);
		diffsimp_q_add(&acc, &g_Q[j]);
		diffsimp_q_add(&acc, &g_Q[k]);
	}
	g_Kf[f] = acc;
}

__global__ void diffsimp_faceQuadricVjp(
    const unsigned int* indices,
    const float* positions,
    size_t stride_bytes,
    const diffsimp_Quadric* g_Kf,
    unsigned int face_count,
    unsigned int vertex_count,
    float mean_area,
    float* face_gv)
{
	const unsigned int f = blockIdx.x * blockDim.x + threadIdx.x;
	if (f >= face_count)
		return;

	float* dst = face_gv + f * 9u;
	const unsigned int i = indices[f * 3u + 0u];
	const unsigned int j = indices[f * 3u + 1u];
	const unsigned int k = indices[f * 3u + 2u];
	if (i >= vertex_count || j >= vertex_count || k >= vertex_count)
	{
		for (int t = 0; t < 9; ++t)
			dst[t] = 0.f;
		return;
	}

	const float* vi = diffsimp_load_pos(positions, stride_bytes, i);
	const float* vj = diffsimp_load_pos(positions, stride_bytes, j);
	const float* vk = diffsimp_load_pos(positions, stride_bytes, k);
	diffsimp_face_quadric_position_vjp(dst, &g_Kf[f], vi, vj, vk, mean_area);
}

__global__ void diffsimp_gatherFacePositionGrad(
    float* g_v,
    const float* face_gv,
    const diffsimp_FaceRef* corners,
    const unsigned int* offsets,
    unsigned int vertex_count)
{
	const unsigned int v = blockIdx.x * blockDim.x + threadIdx.x;
	if (v >= vertex_count)
		return;

	float x = g_v[3u * v + 0u];
	float y = g_v[3u * v + 1u];
	float z = g_v[3u * v + 2u];
	for (unsigned int k = offsets[v]; k < offsets[v + 1u]; ++k)
	{
		const unsigned int face = corners[k].face;
		const unsigned int corner = corners[k].corner;
		const unsigned int base = (face * 3u + corner) * 3u;
		x += face_gv[base + 0u];
		y += face_gv[base + 1u];
		z += face_gv[base + 2u];
	}
	g_v[3u * v + 0u] = x;
	g_v[3u * v + 1u] = y;
	g_v[3u * v + 2u] = z;
}

namespace
{

struct DevMem
{
	void* p;
	size_t cap;

	DevMem()
		: p(0)
		, cap(0)
	{
	}

	~DevMem()
	{
		reset();
	}

	void reset()
	{
		if (p)
			cudaFree(p);
		p = 0;
		cap = 0;
	}

	bool ensure(size_t bytes)
	{
		if (bytes <= cap && (p || bytes == 0))
			return true;
		reset();
		if (bytes == 0)
			return true;
		cudaError_t err = cudaMalloc(&p, bytes);
		if (err != cudaSuccess || !p)
		{
			p = 0;
			cap = 0;
			std::fprintf(stderr, "diffsimp CUDA alloc: %s\n", cudaGetErrorString(err));
			return false;
		}
		cap = bytes;
		return true;
	}

	DevMem(const DevMem&) = delete;
	DevMem& operator=(const DevMem&) = delete;
};

struct BackwardBuffers
{
	DevMem* g_v;
	DevMem* g_Q;
	DevMem* jobs;
	DevMem* indices;
	DevMem* positions;
	DevMem* g_Kf;
	DevMem* face_gv;
	DevMem* corners;
	DevMem* offsets;
};

static bool launch_ok()
{
	const cudaError_t err = diffsimp_launch_status();
	if (err == cudaSuccess)
		return true;
	std::fprintf(stderr, "diffsimp CUDA: %s\n", cudaGetErrorString(err));
	return false;
}

static bool copy_up(DevMem* buf, const void* src, size_t bytes)
{
	if (!buf->ensure(bytes))
		return false;
	if (bytes == 0)
		return true;
	const cudaError_t err = cudaMemcpy(buf->p, src, bytes, cudaMemcpyHostToDevice);
	if (err != cudaSuccess)
	{
		std::fprintf(stderr, "diffsimp CUDA copy: %s\n", cudaGetErrorString(err));
		return false;
	}
	return true;
}

static bool copy_down(void* dst, DevMem* buf, size_t bytes)
{
	if (bytes == 0)
		return true;
	const cudaError_t err = cudaMemcpy(dst, buf->p, bytes, cudaMemcpyDeviceToHost);
	if (err != cudaSuccess)
	{
		std::fprintf(stderr, "diffsimp CUDA copy: %s\n", cudaGetErrorString(err));
		return false;
	}
	return true;
}

struct HostCorner
{
	unsigned int vertex;
	unsigned int face;
	unsigned int corner;
};

static bool host_corner_less(const HostCorner& a, const HostCorner& b)
{
	if (a.vertex != b.vertex)
		return a.vertex < b.vertex;
	if (a.face != b.face)
		return a.face < b.face;
	return a.corner < b.corner;
}

// One slot per corner, ascending (vertex, face, corner). That is the order the CPU adds into each g_v.
static void build_face_refs(
    std::vector<diffsimp_FaceRef>* corners,
    std::vector<unsigned int>* offsets,
    const std::vector<unsigned int>& indices,
    size_t vertex_count)
{
	const size_t face_count = indices.size() / 3;
	std::vector<HostCorner> pairs;
	pairs.reserve(face_count * 3);
	for (size_t f = 0; f < face_count; ++f)
	{
		for (int c = 0; c < 3; ++c)
		{
			const unsigned int v = indices[f * 3 + (size_t)c];
			if (v >= vertex_count)
				continue;
			HostCorner h;
			h.vertex = v;
			h.face = (unsigned int)f;
			h.corner = (unsigned int)c;
			pairs.push_back(h);
		}
	}
	std::sort(pairs.begin(), pairs.end(), host_corner_less);

	offsets->assign(vertex_count + 1, 0);
	for (size_t k = 0; k < pairs.size(); ++k)
		(*offsets)[pairs[k].vertex + 1u]++;
	for (size_t v = 1; v <= vertex_count; ++v)
		(*offsets)[v] += (*offsets)[v - 1];

	corners->resize(pairs.size());
	std::vector<unsigned int> cursor(offsets->begin(), offsets->end() - 1);
	for (size_t k = 0; k < pairs.size(); ++k)
	{
		const unsigned int v = pairs[k].vertex;
		diffsimp_FaceRef ref;
		ref.face = pairs[k].face;
		ref.corner = pairs[k].corner;
		(*corners)[cursor[v]++] = ref;
	}
}

static bool backward_pass(
    BackwardBuffers* buf,
    const diffsimp_Pass& pass,
    const diffsimp_PassReplay& replay,
    size_t vertex_count,
    float eta)
{
	if (replay.rounds.size() != pass.rounds.size() || replay.input_positions.size() != vertex_count * 3)
	{
		std::fprintf(stderr, "diffsimp CUDA: replay does not match history\n");
		return false;
	}

	const unsigned int n = (unsigned int)vertex_count;
	const size_t nrounds = pass.rounds.size();
	for (size_t step = 0; step < nrounds; ++step)
	{
		const size_t r = nrounds - 1 - step;
		const diffsimp_Round& round = pass.rounds[r];
		const diffsimp_RoundReplay& primal = replay.rounds[r];
		if (primal.collapses.size() != round.collapses.size())
		{
			std::fprintf(stderr, "diffsimp CUDA: replay does not match history\n");
			return false;
		}

		std::vector<diffsimp_BackwardCollapse> jobs;
		jobs.reserve(round.collapses.size());
		std::vector<unsigned char> seen(vertex_count, 0);
		for (size_t e = 0; e < round.collapses.size(); ++e)
		{
			const diffsimp_Collapse& col = round.collapses[e];
			const diffsimp_CollapseReplay& cp = primal.collapses[e];
			if ((col.i < vertex_count && seen[col.i]) || (col.j < vertex_count && seen[col.j]))
				std::fprintf(stderr, "diffsimp CUDA: overlapping collapse %u %u\n", col.i, col.j);
			if (col.i < vertex_count)
				seen[col.i] = 1;
			if (col.j < vertex_count)
				seen[col.j] = 1;

			diffsimp_BackwardCollapse job = {};
			job.i = col.i;
			job.j = col.j;
			job.survivor = col.survivor;
			job.removed = col.removed;
			job.placement = col.placement;
			job.clamp = col.clamp;
			job.k_e = col.k_e;
			for (int k = 0; k < 3; ++k)
			{
				job.vi[k] = cp.vi[k];
				job.vj[k] = cp.vj[k];
				job.ve[k] = cp.ve[k];
			}
			job.Qi = cp.Qi;
			job.Qj = cp.Qj;
			jobs.push_back(job);
		}

		if (jobs.empty())
			continue;
		if (!copy_up(buf->jobs, jobs.data(), jobs.size() * sizeof(diffsimp_BackwardCollapse)))
			return false;
		DIFFSIMP_LAUNCH_1D(
		    diffsimp_placementVjp,
		    jobs.size(),
		    static_cast<float*>(buf->g_v->p),
		    static_cast<diffsimp_Quadric*>(buf->g_Q->p),
		    static_cast<const diffsimp_BackwardCollapse*>(buf->jobs->p),
		    (unsigned int)jobs.size(),
		    n,
		    eta);
		if (!launch_ok())
			return false;
	}

	const size_t face_count = pass.input_indices.size() / 3;
	if (face_count == 0 || pass.mean_area == 0.f)
		return true;

	const size_t index_n = face_count * 3;
	if (!copy_up(buf->indices, pass.input_indices.data(), index_n * sizeof(unsigned int)))
		return false;
	if (!copy_up(buf->positions, replay.input_positions.data(), vertex_count * 3 * sizeof(float)))
		return false;
	if (!buf->g_Kf->ensure(face_count * sizeof(diffsimp_Quadric)))
		return false;
	if (!buf->face_gv->ensure(face_count * 9 * sizeof(float)))
		return false;

	DIFFSIMP_LAUNCH_1D(
	    diffsimp_accumulateFaceQuadricGrad,
	    face_count,
	    static_cast<const unsigned int*>(buf->indices->p),
	    static_cast<const diffsimp_Quadric*>(buf->g_Q->p),
	    (unsigned int)face_count,
	    n,
	    static_cast<diffsimp_Quadric*>(buf->g_Kf->p));
	if (!launch_ok())
		return false;

	DIFFSIMP_LAUNCH_1D(
	    diffsimp_faceQuadricVjp,
	    face_count,
	    static_cast<const unsigned int*>(buf->indices->p),
	    static_cast<const float*>(buf->positions->p),
	    sizeof(float) * 3,
	    static_cast<const diffsimp_Quadric*>(buf->g_Kf->p),
	    (unsigned int)face_count,
	    n,
	    pass.mean_area,
	    static_cast<float*>(buf->face_gv->p));
	if (!launch_ok())
		return false;

	std::vector<diffsimp_FaceRef> corners;
	std::vector<unsigned int> offsets;
	build_face_refs(&corners, &offsets, pass.input_indices, vertex_count);
	if (!copy_up(buf->offsets, offsets.data(), offsets.size() * sizeof(unsigned int)))
		return false;
	if (!copy_up(buf->corners, corners.empty() ? 0 : corners.data(), corners.size() * sizeof(diffsimp_FaceRef)))
		return false;

	DIFFSIMP_LAUNCH_1D(
	    diffsimp_gatherFacePositionGrad,
	    vertex_count,
	    static_cast<float*>(buf->g_v->p),
	    static_cast<const float*>(buf->face_gv->p),
	    static_cast<const diffsimp_FaceRef*>(buf->corners->p),
	    static_cast<const unsigned int*>(buf->offsets->p),
	    n);
	return launch_ok();
}

} // namespace

void diffsimp_backwardCuda(
    float* g_positions_in,
    const float* g_positions_out,
    const diffsimp_History* history,
    const diffsimp_Mesh* mesh)
{
	diffsimp_clear_launch_error();

	if (g_positions_in == nullptr || g_positions_out == nullptr || mesh == nullptr)
		return;

	const size_t n = mesh->vertex_count;
	if (history == nullptr || n == 0)
	{
		std::memset(g_positions_in, 0, n * 3 * sizeof(float));
		return;
	}

	const size_t stride_floats = mesh->vertex_positions_stride / sizeof(float);
	std::vector<float> scratch(n * stride_floats);
	std::vector<diffsimp_PassReplay> replays;
	diffsimp_replayCollect(scratch.data(), &replays, history, mesh);
	if (replays.size() != history->passes.size())
	{
		std::fprintf(stderr, "diffsimp CUDA: replay does not match history\n");
		std::memset(g_positions_in, 0, n * 3 * sizeof(float));
		return;
	}

	const float eta = diffsimp_defaultConfig(0).eta;
	DevMem g_out_buf, g_v_buf, g_Q_buf, job_buf, index_buf, pos_buf, gk_buf, face_gv_buf, corner_buf, offset_buf;

	const auto fail = [&]()
	{
		std::memset(g_positions_in, 0, n * 3 * sizeof(float));
	};

	if (!copy_up(&g_out_buf, g_positions_out, n * 3 * sizeof(float)))
	{
		fail();
		return;
	}
	if (!g_v_buf.ensure(n * 3 * sizeof(float)) || !g_Q_buf.ensure(n * sizeof(diffsimp_Quadric)))
	{
		fail();
		return;
	}

	DIFFSIMP_LAUNCH_1D(
	    diffsimp_initTerminalGrad,
	    n,
	    static_cast<float*>(g_v_buf.p),
	    static_cast<diffsimp_Quadric*>(g_Q_buf.p),
	    static_cast<const float*>(g_out_buf.p),
	    (unsigned int)n);
	if (!launch_ok())
	{
		fail();
		return;
	}

	BackwardBuffers buf;
	buf.g_v = &g_v_buf;
	buf.g_Q = &g_Q_buf;
	buf.jobs = &job_buf;
	buf.indices = &index_buf;
	buf.positions = &pos_buf;
	buf.g_Kf = &gk_buf;
	buf.face_gv = &face_gv_buf;
	buf.corners = &corner_buf;
	buf.offsets = &offset_buf;

	const size_t npasses = history->passes.size();
	for (size_t step = 0; step < npasses; ++step)
	{
		if (step > 0)
		{
			DIFFSIMP_LAUNCH_1D(diffsimp_zeroQuadricGrad, n, static_cast<diffsimp_Quadric*>(g_Q_buf.p), (unsigned int)n);
			if (!launch_ok())
			{
				fail();
				return;
			}
		}
		const size_t p = npasses - 1 - step;
		if (!backward_pass(&buf, history->passes[p], replays[p], n, eta))
		{
			fail();
			return;
		}
	}

	if (!copy_down(g_positions_in, &g_v_buf, n * 3 * sizeof(float)))
		fail();
}
