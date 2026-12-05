// SPDX-License-Identifier: MIT

#include "diffsimp.h"
#include "forward.h"
#include "history_internal.h"
#include "placement.h"
#include "quadric.h"

#include <cmath>
#include <cstring>
#include <vector>

// Factorized backward (Sec. 4.3). Vertex quadrics are differentiable intermediates.
// Pass Jacobian (eq. 5):
//   D_p := ∂V_p/∂V_{p-1} = [I  0] J_{R_p} ... J_1 [ I ; ∂Q_{p-1}/∂V_{p-1} ],
//   ∂C_σ/∂V_θ = D_P ... D_1
// Round Jacobian (eq. 6): J_r = (⊕_{e in E_r} J_e^{(r)}) ⊕ I.
// Initialise g^{(R_p)} = (∇_{V_p} L, 0) and apply g^{(r-1)} = J_r^T g^{(r)} in reverse-round order.
//
// Quadric reduction forest (eq. 7): Q_e^{(r)} = Q_i^{(r-1)} + Q_j^{(r-1)}, so both endpoints receive
//   g_{Q_i}^{(r-1)} = g_{Q_j}^{(r-1)} = g_{Q_e}^{(r)} + (∂v_e^{(r)}/∂Q_e^{(r)})^T g_{v_e}^{(r)}.
// G_e = (∂v_e/∂Q_e)^T g_{v_e} is the placement VJP, stored as the 4×4 (eq. S7)
//   G_e = [ G_A    (1/2) G_b ]
//         [ (1/2) G_b^T   0  ]
// and is added to both endpoint quadric gradients.
//
// At pass-input leaves (eq. 8): g_{K_f} = Σ_{i in f} g_{Q_i}^{(0)} and
//   ∇_{v_i^{(0)}} L = g_{v_i}^{(0)} + Σ_{f ∋ i} (∂K_f/∂v_i^{(0)})^T g_{K_f}.
//
// Face-quadric VJP (Appendix B.4, eqs. S15–S17). Incoming g_{K_f} = g_{Q_i}^{(0)}+g_{Q_j}^{(0)}+g_{Q_k}^{(0)}.
//   g_{p_f} = 2 w_f sym(g_{K_f}) p_f,    g_{w_f} = p_f^T g_{K_f} p_f.
// Partition g_{p_f} = (g_{n_f}^T, g_{d_f})^T. Total normal gradient g̃_{n_f} = g_{n_f} - g_{d_f} v_i, then
//   g_s = (1/||s||) (I - n_f n_f^T) g̃_{n_f} + (g_{w_f} / (2 ā)) n_f.
//   g_{v_j}^f = (v_k - v_i) × g_s,
//   g_{v_k}^f = g_s × (v_j - v_i),
//   g_{v_i}^f = -g_{d_f} n_f - g_{v_j}^f - g_{v_k}^f.
// ā is the stored pass mean area and is not differentiated. Degenerate faces (||s||=0) are skipped.

namespace
{

struct QuadricGrad
{
	float A[9];
	float b[3];
	float c;
};

static void cross3(const float* a, const float* b, float out[3])
{
	out[0] = a[1] * b[2] - a[2] * b[1];
	out[1] = a[2] * b[0] - a[0] * b[2];
	out[2] = a[0] * b[1] - a[1] * b[0];
}

static float dot3(const float* a, const float* b)
{
	return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

static float norm3(const float v[3])
{
	return std::sqrt(dot3(v, v));
}

static void load3(float out[3], const std::vector<float>& g, unsigned int v)
{
	out[0] = g[3 * v + 0];
	out[1] = g[3 * v + 1];
	out[2] = g[3 * v + 2];
}

static void store3(std::vector<float>& g, unsigned int v, const float in[3])
{
	g[3 * v + 0] = in[0];
	g[3 * v + 1] = in[1];
	g[3 * v + 2] = in[2];
}

static void add3(std::vector<float>& g, unsigned int v, const float in[3])
{
	g[3 * v + 0] += in[0];
	g[3 * v + 1] += in[1];
	g[3 * v + 2] += in[2];
}

// g_Qe + G_e. G_e's scalar block is 0 (c_e does not affect placement).
static QuadricGrad addGe(const QuadricGrad& g_Qe, const diffsimp_PlacementVjp& vjp)
{
	QuadricGrad g = g_Qe;
	for (int i = 0; i < 9; ++i)
		g.A[i] += vjp.G_A[i];
	g.b[0] += vjp.G_b[0];
	g.b[1] += vjp.G_b[1];
	g.b[2] += vjp.G_b[2];
	return g;
}

static QuadricGrad sumGrad(const QuadricGrad& a, const QuadricGrad& b)
{
	QuadricGrad g;
	for (int i = 0; i < 9; ++i)
		g.A[i] = a.A[i] + b.A[i];
	g.b[0] = a.b[0] + b.b[0];
	g.b[1] = a.b[1] + b.b[1];
	g.b[2] = a.b[2] + b.b[2];
	g.c = a.c + b.c;
	return g;
}

// S15–S17 for every non-degenerate pass-input face. Adds g_v^f onto the direct g_v.
static void faceQuadricVjp(
    std::vector<float>& g_v,
    const std::vector<QuadricGrad>& g_Q,
    const std::vector<float>& positions,
    const std::vector<unsigned int>& indices,
    float mean_area)
{
	// w_f = 0 when ā = 0, so K_f is identically zero and contributes no position gradient.
	if (mean_area == 0.f)
		return;

	const size_t face_count = indices.size() / 3;
	for (size_t f = 0; f < face_count; ++f)
	{
		const unsigned int i = indices[f * 3 + 0];
		const unsigned int j = indices[f * 3 + 1];
		const unsigned int k = indices[f * 3 + 2];
		const float* vi = &positions[3 * i];
		const float* vj = &positions[3 * j];
		const float* vk = &positions[3 * k];

		// S14 geometry at the pass input. ā is held fixed.
		const float ej[3] = {vj[0] - vi[0], vj[1] - vi[1], vj[2] - vi[2]};
		const float ek[3] = {vk[0] - vi[0], vk[1] - vi[1], vk[2] - vi[2]};
		float s[3];
		cross3(ej, ek, s);
		const float slen = norm3(s);
		if (slen == 0.f)
			continue;

		const float inv_slen = 1.f / slen;
		const float n[3] = {s[0] * inv_slen, s[1] * inv_slen, s[2] * inv_slen};
		const float d = -dot3(n, vi);
		const float w = slen / (2.f * mean_area);

		// eq. 8: g_{K_f} = g_{Q_i}^{(0)} + g_{Q_j}^{(0)} + g_{Q_k}^{(0)}
		const QuadricGrad gK = sumGrad(sumGrad(g_Q[i], g_Q[j]), g_Q[k]);

		// sym(g_K) in the S7 layout [G_A, 1/2 G_b; 1/2 G_b^T, G_c].
		float GA[9];
		for (int r = 0; r < 3; ++r)
		{
			for (int c = 0; c < 3; ++c)
				GA[r * 3 + c] = 0.5f * (gK.A[r * 3 + c] + gK.A[c * 3 + r]);
		}

		const float p[4] = {n[0], n[1], n[2], d};
		float Gp[4];
		for (int r = 0; r < 3; ++r)
		{
			Gp[r] = GA[r * 3 + 0] * p[0] + GA[r * 3 + 1] * p[1] + GA[r * 3 + 2] * p[2] + 0.5f * gK.b[r] * p[3];
		}
		Gp[3] = 0.5f * (gK.b[0] * p[0] + gK.b[1] * p[1] + gK.b[2] * p[2]) + gK.c * p[3];

		// g_p = 2 w sym(g_K) p,  g_w = p^T g_K p.
		float g_p[4];
		for (int t = 0; t < 4; ++t)
			g_p[t] = 2.f * w * Gp[t];
		const float g_w = p[0] * Gp[0] + p[1] * Gp[1] + p[2] * Gp[2] + p[3] * Gp[3];

		const float g_n[3] = {g_p[0], g_p[1], g_p[2]};
		const float g_d = g_p[3];
		const float g_tilde[3] = {
		    g_n[0] - g_d * vi[0],
		    g_n[1] - g_d * vi[1],
		    g_n[2] - g_d * vi[2]};

		const float n_dot = dot3(n, g_tilde);
		const float w_coef = g_w / (2.f * mean_area);
		float g_s[3];
		for (int t = 0; t < 3; ++t)
			g_s[t] = (g_tilde[t] - n[t] * n_dot) * inv_slen + w_coef * n[t];

		float g_vj[3], g_vk[3], g_vi[3];
		cross3(ek, g_s, g_vj);
		cross3(g_s, ej, g_vk);
		for (int t = 0; t < 3; ++t)
			g_vi[t] = -g_d * n[t] - g_vj[t] - g_vk[t];

		add3(g_v, i, g_vi);
		add3(g_v, j, g_vj);
		add3(g_v, k, g_vk);
	}
}

static void reversePass(
    std::vector<float>& g_v,
    const diffsimp_Pass& pass,
    const diffsimp_PassReplay& replay,
    const diffsimp_Config* config)
{
	const size_t n = g_v.size() / 3;
	std::vector<QuadricGrad> g_Q(n);

	const size_t nrounds = pass.rounds.size();
	for (size_t step = 0; step < nrounds; ++step)
	{
		const size_t r = nrounds - 1 - step;
		const diffsimp_Round& round = pass.rounds[r];
		const diffsimp_RoundReplay& primal = replay.rounds[r];
		const size_t nedge = round.collapses.size();

		for (size_t e = 0; e < nedge; ++e)
		{
			const diffsimp_Collapse& col = round.collapses[e];
			const diffsimp_CollapseReplay& cp = primal.collapses[e];

			float g_ve[3];
			float g_removed[3];
			load3(g_ve, g_v, col.survivor);
			load3(g_removed, g_v, col.removed);

			diffsimp_PlacementResult forward = {};
			forward.ve[0] = cp.ve[0];
			forward.ve[1] = cp.ve[1];
			forward.ve[2] = cp.ve[2];
			forward.placement = col.placement;
			forward.clamp = col.clamp;
			forward.k_e = col.k_e;

			diffsimp_PlacementVjp vjp;
			diffsimp_placeEdgeVjp(&vjp, g_ve, cp.vi, cp.vj, &cp.Qi, &cp.Qj, &forward, config);

			// eq. 7. Read g_{Q_e} before either endpoint is overwritten.
			const QuadricGrad g_endpoint = addGe(g_Q[col.survivor], vjp);
			g_Q[col.i] = g_endpoint;
			g_Q[col.j] = g_endpoint;

			// Placement position VJP replaces both endpoints. g_ve is fully consumed
			// by placeEdgeVjp, so it is not added again onto the survivor (its
			// pre-collapse position was overwritten by v_e). The removed vertex keeps
			// its pre-collapse position, so that identity gradient is added back.
			float g_i[3] = {vjp.g_vi[0], vjp.g_vi[1], vjp.g_vi[2]};
			float g_j[3] = {vjp.g_vj[0], vjp.g_vj[1], vjp.g_vj[2]};
			if (col.removed == col.i)
			{
				g_i[0] += g_removed[0];
				g_i[1] += g_removed[1];
				g_i[2] += g_removed[2];
			}
			else
			{
				g_j[0] += g_removed[0];
				g_j[1] += g_removed[1];
				g_j[2] += g_removed[2];
			}
			store3(g_v, col.i, g_i);
			store3(g_v, col.j, g_j);
		}
	}

	faceQuadricVjp(g_v, g_Q, replay.input_positions, pass.input_indices, pass.mean_area);
}

} // namespace

void diffsimp_backwardCpu(
	float* g_positions_in,
	const float* g_positions_out,
	const diffsimp_History* history,
	const diffsimp_Mesh* mesh)
{
	if (g_positions_in == nullptr || g_positions_out == nullptr || mesh == nullptr)
		return;

	const size_t n = mesh->vertex_count;
	if (history == nullptr || n == 0)
	{
		std::memset(g_positions_in, 0, n * 3 * sizeof(float));
		return;
	}

	const size_t stride = mesh->vertex_positions_stride;
	if (!history->compact_l2g.empty() &&
	    history->compact_passes.size() == history->passes.size() &&
	    n == history->vertex_count)
	{
		const size_t local_n = history->compact_l2g.size();
		std::vector<float> local_in(local_n * 3);
		std::vector<float> local_scratch(local_n * 3);
		std::vector<float> g_local(local_n * 3);
		for (size_t lv = 0; lv < local_n; ++lv)
		{
			const unsigned int gv = history->compact_l2g[lv];
			const float* p = reinterpret_cast<const float*>(
			    reinterpret_cast<const unsigned char*>(mesh->vertex_positions) + stride * gv);
			local_in[3 * lv + 0] = p[0];
			local_in[3 * lv + 1] = p[1];
			local_in[3 * lv + 2] = p[2];
			g_local[3 * lv + 0] = g_positions_out[3 * gv + 0];
			g_local[3 * lv + 1] = g_positions_out[3 * gv + 1];
			g_local[3 * lv + 2] = g_positions_out[3 * gv + 2];
		}

		std::vector<diffsimp_PassReplay> replays;
		diffsimp_replayPasses(
		    local_scratch.data(),
		    sizeof(float) * 3,
		    &replays,
		    local_in.data(),
		    sizeof(float) * 3,
		    local_n,
		    history->eta,
		    history->compact_passes);

		diffsimp_Config config = diffsimp_defaultConfig(0);
		config.eta = history->eta;
		const size_t npasses = history->compact_passes.size();
		for (size_t step = 0; step < npasses; ++step)
		{
			const size_t p = npasses - 1 - step;
			reversePass(g_local, history->compact_passes[p], replays[p], &config);
		}

		std::memcpy(g_positions_in, g_positions_out, n * 3 * sizeof(float));
		for (size_t lv = 0; lv < local_n; ++lv)
		{
			const unsigned int gv = history->compact_l2g[lv];
			g_positions_in[3 * gv + 0] = g_local[3 * lv + 0];
			g_positions_in[3 * gv + 1] = g_local[3 * lv + 1];
			g_positions_in[3 * gv + 2] = g_local[3 * lv + 2];
		}
		return;
	}

	const size_t stride_floats = stride / sizeof(float);
	std::vector<float> scratch(n * stride_floats);
	std::vector<diffsimp_PassReplay> replays;
	diffsimp_replayCollect(scratch.data(), &replays, history, mesh);

	std::vector<float> g_v(n * 3);
	std::memcpy(g_v.data(), g_positions_out, n * 3 * sizeof(float));

	diffsimp_Config config = diffsimp_defaultConfig(0);
	config.eta = history->eta;
	const size_t npasses = history->passes.size();
	for (size_t step = 0; step < npasses; ++step)
	{
		const size_t p = npasses - 1 - step;
		reversePass(g_v, history->passes[p], replays[p], &config);
	}

	std::memcpy(g_positions_in, g_v.data(), n * 3 * sizeof(float));
}
