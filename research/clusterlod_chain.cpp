#include "clusterlod_chain.h"

#include "diffsimp/src/forward.h"
#include "diffsimp/src/history_internal.h"

#include <cmath>
#include <cstring>
#include <float.h>
#include <vector>

namespace
{

static bool hasNonZero(const std::vector<float>& v)
{
	for (size_t i = 0; i < v.size(); ++i)
		if (v[i] != 0.f)
			return true;
	return false;
}

static bool hasNonZeroCompact(const std::vector<float>& v, const std::vector<unsigned int>& l2g)
{
	for (size_t lv = 0; lv < l2g.size(); ++lv)
	{
		const unsigned int gv = l2g[lv];
		if (v[3 * gv + 0] != 0.f || v[3 * gv + 1] != 0.f || v[3 * gv + 2] != 0.f)
			return true;
	}
	return false;
}

static void backwardDispatch(
    float* g_in,
    const float* g_out,
    const diffsimp_History* history,
    const diffsimp_Mesh* mesh)
{
#ifdef DIFFSIMP_CUDA
	if (diffsimp_cudaAvailable() && !diffsimp_cudaEmulated())
	{
		diffsimp_backwardCuda(g_in, g_out, history, mesh);
		return;
	}
#endif
	diffsimp_backwardCpu(g_in, g_out, history, mesh);
}

static void applyStep(
    std::vector<float>& out,
    const std::vector<float>& base,
    const std::vector<float>& dir,
    size_t n,
    float lr_scale,
    float max_vertex_step)
{
	out.resize(n * 3);
	for (size_t v = 0; v < n; ++v)
	{
		float dx = lr_scale * dir[3 * v + 0];
		float dy = lr_scale * dir[3 * v + 1];
		float dz = lr_scale * dir[3 * v + 2];
		if (max_vertex_step > 0.f)
		{
			float len = sqrtf(dx * dx + dy * dy + dz * dz);
			if (len > max_vertex_step)
			{
				float s = max_vertex_step / len;
				dx *= s;
				dy *= s;
				dz *= s;
			}
		}
		out[3 * v + 0] = base[3 * v + 0] - dx;
		out[3 * v + 1] = base[3 * v + 1] - dy;
		out[3 * v + 2] = base[3 * v + 2] - dz;
	}
}

} // namespace

void clodChainBindHistories(
    clodGroupRecord* records,
    const int* depths,
    const float* errors,
    size_t emitted_count,
    diffsimp_History* const* histories,
    size_t history_count,
    size_t vertex_count)
{
	if (!records)
		return;

	for (size_t i = 0; i < emitted_count; ++i)
	{
		clodGroupRecord rec = {};
		rec.depth = depths ? depths[i] : 0;
		rec.group_id = (int)i;
		rec.vertex_count = vertex_count;
		rec.history = NULL;
		// Same index as the hook call. Do not compact past terminal attempts:
		// those still occupy group_histories[i] and belong to emitted group i.
		const bool terminal = errors && errors[i] == FLT_MAX;
		if (!terminal && histories && i < history_count)
			rec.history = histories[i];
		records[i] = rec;
	}
}

void clodChainReplay(
    float* const* snapshots,
    float* final_positions,
    const float* base_positions,
    const clodGroupRecord* groups,
    size_t group_count,
    size_t vertex_count)
{
	if (!base_positions || vertex_count == 0)
		return;

	const size_t n = vertex_count;
	std::vector<float> work(base_positions, base_positions + n * 3);
	std::vector<float> next;
	std::vector<float> local_in;
	std::vector<float> local_out;

	for (size_t i = 0; i < group_count; ++i)
	{
		if (snapshots && snapshots[i])
			std::memcpy(snapshots[i], work.data(), n * 3 * sizeof(float));

		const diffsimp_History* history = groups ? groups[i].history : NULL;
		if (!history)
			continue;

		if (!history->compact_l2g.empty() &&
		    history->compact_passes.size() == history->passes.size() &&
		    n == history->vertex_count)
		{
			const size_t local_n = history->compact_l2g.size();
			local_in.resize(local_n * 3);
			local_out.resize(local_n * 3);
			for (size_t lv = 0; lv < local_n; ++lv)
			{
				const unsigned int gv = history->compact_l2g[lv];
				local_in[3 * lv + 0] = work[3 * gv + 0];
				local_in[3 * lv + 1] = work[3 * gv + 1];
				local_in[3 * lv + 2] = work[3 * gv + 2];
			}
			diffsimp_replayPasses(
			    local_out.data(),
			    sizeof(float) * 3,
			    NULL,
			    local_in.data(),
			    sizeof(float) * 3,
			    local_n,
			    history->eta,
			    history->compact_passes);
			for (size_t lv = 0; lv < local_n; ++lv)
			{
				const unsigned int gv = history->compact_l2g[lv];
				work[3 * gv + 0] = local_out[3 * lv + 0];
				work[3 * gv + 1] = local_out[3 * lv + 1];
				work[3 * gv + 2] = local_out[3 * lv + 2];
			}
			continue;
		}

		next.resize(n * 3);
		diffsimp_Mesh mesh = {};
		mesh.vertex_positions = work.data();
		mesh.vertex_count = n;
		mesh.vertex_positions_stride = sizeof(float) * 3;
		if (!history->original_indices.empty())
		{
			mesh.indices = history->original_indices.data();
			mesh.index_count = history->original_indices.size();
		}
		if (!history->vertex_lock.empty())
			mesh.vertex_lock = history->vertex_lock.data();

		diffsimp_replayForward(next.data(), NULL, NULL, history, &mesh);
		work.swap(next);
	}

	if (final_positions)
		std::memcpy(final_positions, work.data(), n * 3 * sizeof(float));
}

void clodChainBackwardSnapshots(
    float* g_input,
    const float* const* g_groups,
    const float* g_final,
    const float* const* group_snapshots,
    const clodGroupRecord* groups,
    size_t group_count,
    const diffsimp_Mesh* original_mesh)
{
	if (!g_input || !original_mesh)
		return;

	const size_t n = original_mesh->vertex_count;
	if (n == 0)
		return;

	std::vector<float> g(n * 3, 0.f);
	if (g_final)
		std::memcpy(g.data(), g_final, n * 3 * sizeof(float));

	std::vector<float> packed;
	std::vector<float> g_in(n * 3);

	// Emission order is depth-major. Walking it backwards is coarse to fine,
	// and within one depth it undoes the hook calls from last to first.
	for (size_t step = group_count; step-- > 0;)
	{
		const diffsimp_History* history = groups ? groups[step].history : NULL;
		const bool active = history &&
		                    ((!history->compact_l2g.empty() && n == history->vertex_count)
		                         ? hasNonZeroCompact(g, history->compact_l2g)
		                         : hasNonZero(g));
		if (active)
		{
			const float* pos = NULL;
			size_t stride = sizeof(float) * 3;
			if (group_snapshots && group_snapshots[step])
				pos = group_snapshots[step];
			else if (history->original_positions.size() == n * 3)
				pos = history->original_positions.data();
			else if (original_mesh->vertex_positions && original_mesh->vertex_positions_stride >= sizeof(float) * 3)
			{
				stride = original_mesh->vertex_positions_stride;
				if (stride == sizeof(float) * 3)
					pos = original_mesh->vertex_positions;
				else
				{
					packed.resize(n * 3);
					for (size_t v = 0; v < n; ++v)
					{
						const float* src = reinterpret_cast<const float*>(
						    reinterpret_cast<const unsigned char*>(original_mesh->vertex_positions) + stride * v);
						packed[3 * v + 0] = src[0];
						packed[3 * v + 1] = src[1];
						packed[3 * v + 2] = src[2];
					}
					pos = packed.data();
					stride = sizeof(float) * 3;
				}
			}

			if (pos)
			{
				diffsimp_Mesh mesh = {};
				mesh.vertex_positions = pos;
				mesh.vertex_count = n;
				mesh.vertex_positions_stride = stride;
				if (!history->original_indices.empty())
				{
					mesh.indices = history->original_indices.data();
					mesh.index_count = history->original_indices.size();
				}
				else
				{
					mesh.indices = original_mesh->indices;
					mesh.index_count = original_mesh->index_count;
				}
				if (!history->vertex_lock.empty())
					mesh.vertex_lock = history->vertex_lock.data();

				backwardDispatch(g_in.data(), g.data(), history, &mesh);
				g.swap(g_in);
			}
		}

		if (g_groups && g_groups[step])
		{
			const float* gs = g_groups[step];
			for (size_t k = 0; k < n * 3; ++k)
				g[k] += gs[k];
		}
	}

	std::memcpy(g_input, g.data(), n * 3 * sizeof(float));
}

void clodChainBackward(
    float* g_input,
    const float* g_cut,
    const clodGroupRecord* groups,
    size_t group_count,
    const diffsimp_Mesh* original_mesh)
{
	clodChainBackwardSnapshots(g_input, NULL, g_cut, NULL, groups, group_count, original_mesh);
}

clodChainOptimizeStats clodChainOptimize(
    float* base_positions,
    float* const* snapshots,
    const clodGroupRecord* groups,
    size_t group_count,
    const diffsimp_Mesh* original_mesh,
    const unsigned char* vertex_lock,
    const unsigned int* position_remap,
    clodChainLossFn loss_fn,
    void* loss_context,
    const clodChainOptimizeConfig* config)
{
	clodChainOptimizeStats stats = {};
	if (!base_positions || !original_mesh || !loss_fn || !config)
		return stats;

	const size_t n = original_mesh->vertex_count;
	if (n == 0)
		return stats;

	std::vector<float> initial_pos(base_positions, base_positions + n * 3);
	std::vector<float> cur_pos = initial_pos;

	std::vector<unsigned char> eff_lock(n, 0);
	if (vertex_lock)
	{
		for (size_t v = 0; v < n; ++v)
			if (vertex_lock[v] & 1)
				eff_lock[v] = 1;
	}
	if (position_remap)
	{
		std::vector<unsigned char> canon_lock(n, 0);
		for (size_t v = 0; v < n; ++v)
		{
			unsigned int r = position_remap[v] < n ? position_remap[v] : (unsigned int)v;
			if (eff_lock[v])
				canon_lock[r] = 1;
		}
		for (size_t v = 0; v < n; ++v)
		{
			unsigned int r = position_remap[v] < n ? position_remap[v] : (unsigned int)v;
			eff_lock[v] = canon_lock[r];
		}
	}

	std::vector<std::vector<float>> cur_snaps(group_count, std::vector<float>(n * 3, 0.f));
	std::vector<std::vector<float>> trial_snaps(group_count, std::vector<float>(n * 3, 0.f));
	std::vector<std::vector<float>> g_group_bufs(group_count, std::vector<float>(n * 3, 0.f));

	std::vector<float*> cur_snap_ptrs(group_count);
	std::vector<const float*> cur_snap_cptrs(group_count);
	std::vector<float*> trial_snap_ptrs(group_count);
	std::vector<const float*> trial_snap_cptrs(group_count);
	std::vector<float*> g_group_ptrs(group_count);
	std::vector<const float*> g_group_cptrs(group_count);

	for (size_t i = 0; i < group_count; ++i)
	{
		cur_snap_ptrs[i] = cur_snaps[i].data();
		cur_snap_cptrs[i] = cur_snaps[i].data();
		trial_snap_ptrs[i] = trial_snaps[i].data();
		trial_snap_cptrs[i] = trial_snaps[i].data();
		g_group_ptrs[i] = g_group_bufs[i].data();
		g_group_cptrs[i] = g_group_bufs[i].data();
	}

	const float anchor_w = config->anchor_weight > 0.f ? config->anchor_weight : 0.f;

	auto anchorLoss = [&](const std::vector<float>& pos) -> float {
		if (anchor_w <= 0.f)
			return 0.f;
		double sum = 0.0;
		for (size_t k = 0; k < n * 3; ++k)
		{
			double d = double(pos[k]) - double(initial_pos[k]);
			sum += d * d;
		}
		return float(0.5 * double(anchor_w) * sum / double(n));
	};

	auto evalAt = [&](const std::vector<float>& pos, std::vector<float*>& sptrs, std::vector<const float*>& scptrs, bool with_grad) -> float {
		clodChainReplay(
		    group_count ? sptrs.data() : NULL,
		    NULL,
		    pos.data(),
		    groups,
		    group_count,
		    n);
		if (with_grad)
		{
			for (size_t i = 0; i < group_count; ++i)
				std::memset(g_group_bufs[i].data(), 0, n * 3 * sizeof(float));
		}
		float l = loss_fn(
		    loss_context,
		    group_count ? scptrs.data() : NULL,
		    group_count,
		    (with_grad && group_count) ? g_group_ptrs.data() : NULL);
		return l + anchorLoss(pos);
	};

	float cur_loss = evalAt(cur_pos, cur_snap_ptrs, cur_snap_cptrs, config->steps > 0);
	stats.loss_initial = cur_loss;
	stats.loss_final = cur_loss;

	const float beta1 = 0.9f;
	const float beta2 = 0.999f;
	const float adam_eps = 1e-8f;
	std::vector<float> adam_m(n * 3, 0.f);
	std::vector<float> adam_v(n, 0.f);
	int adam_t = 0;

	std::vector<float> g_base(n * 3, 0.f);
	std::vector<float> dir_adam(n * 3, 0.f);
	std::vector<float> dir_gd(n * 3, 0.f);
	std::vector<float> next_m(n * 3, 0.f);
	std::vector<float> next_v(n, 0.f);
	std::vector<float> trial_pos(n * 3, 0.f);

	for (int s = 0; s < config->steps; ++s)
	{
		clodChainBackwardSnapshots(
		    g_base.data(),
		    group_count ? g_group_cptrs.data() : NULL,
		    NULL,
		    group_count ? cur_snap_cptrs.data() : NULL,
		    groups,
		    group_count,
		    original_mesh);

		if (anchor_w > 0.f)
		{
			const float scale = anchor_w / float(n);
			for (size_t k = 0; k < n * 3; ++k)
				g_base[k] += scale * (cur_pos[k] - initial_pos[k]);
		}

		for (size_t v = 0; v < n; ++v)
		{
			if (!std::isfinite(g_base[3 * v + 0]) || !std::isfinite(g_base[3 * v + 1]) || !std::isfinite(g_base[3 * v + 2]))
			{
				g_base[3 * v + 0] = 0.f;
				g_base[3 * v + 1] = 0.f;
				g_base[3 * v + 2] = 0.f;
			}
		}

		if (position_remap)
		{
			std::vector<float> welded(n * 3, 0.f);
			for (size_t v = 0; v < n; ++v)
			{
				unsigned int r = position_remap[v] < n ? position_remap[v] : (unsigned int)v;
				welded[3 * r + 0] += g_base[3 * v + 0];
				welded[3 * r + 1] += g_base[3 * v + 1];
				welded[3 * r + 2] += g_base[3 * v + 2];
			}
			for (size_t v = 0; v < n; ++v)
			{
				unsigned int r = position_remap[v] < n ? position_remap[v] : (unsigned int)v;
				g_base[3 * v + 0] = welded[3 * r + 0];
				g_base[3 * v + 1] = welded[3 * r + 1];
				g_base[3 * v + 2] = welded[3 * r + 2];
			}
		}

		bool any_grad = false;
		for (size_t v = 0; v < n; ++v)
		{
			if (eff_lock[v])
			{
				g_base[3 * v + 0] = 0.f;
				g_base[3 * v + 1] = 0.f;
				g_base[3 * v + 2] = 0.f;
				continue;
			}
			if (g_base[3 * v + 0] != 0.f || g_base[3 * v + 1] != 0.f || g_base[3 * v + 2] != 0.f)
				any_grad = true;
		}
		if (!any_grad)
			break;

		// Vector-norm Adam preserves 3D gradient direction while normalising
		// across vertices with different ray coverage or quadric conditioning.
		// Fallback dir_gd uses true steepest descent scaled by max vertex
		// gradient norm so small-gradient vertices do not dominate line search.
		float max_gnorm = 0.f;
		for (size_t v = 0; v < n; ++v)
		{
			const float gx = g_base[3 * v + 0];
			const float gy = g_base[3 * v + 1];
			const float gz = g_base[3 * v + 2];
			const float gnorm = sqrtf(gx * gx + gy * gy + gz * gz);
			if (gnorm > max_gnorm)
				max_gnorm = gnorm;
		}
		const float inv_max_gnorm = max_gnorm > 0.f ? (1.f / max_gnorm) : 0.f;

		const int next_t = adam_t + 1;
		const float bc1 = 1.f - powf(beta1, float(next_t));
		const float bc2 = 1.f - powf(beta2, float(next_t));
		for (size_t v = 0; v < n; ++v)
		{
			const float gx = g_base[3 * v + 0];
			const float gy = g_base[3 * v + 1];
			const float gz = g_base[3 * v + 2];
			const float g2 = gx * gx + gy * gy + gz * gz;

			next_m[3 * v + 0] = beta1 * adam_m[3 * v + 0] + (1.f - beta1) * gx;
			next_m[3 * v + 1] = beta1 * adam_m[3 * v + 1] + (1.f - beta1) * gy;
			next_m[3 * v + 2] = beta1 * adam_m[3 * v + 2] + (1.f - beta1) * gz;
			next_v[v] = beta2 * adam_v[v] + (1.f - beta2) * g2;

			const float mhx = next_m[3 * v + 0] / bc1;
			const float mhy = next_m[3 * v + 1] / bc1;
			const float mhz = next_m[3 * v + 2] / bc1;
			const float denom = sqrtf(next_v[v] / bc2) + adam_eps;
			dir_adam[3 * v + 0] = mhx / denom;
			dir_adam[3 * v + 1] = mhy / denom;
			dir_adam[3 * v + 2] = mhz / denom;

			dir_gd[3 * v + 0] = gx * inv_max_gnorm;
			dir_gd[3 * v + 1] = gy * inv_max_gnorm;
			dir_gd[3 * v + 2] = gz * inv_max_gnorm;
		}

		stats.steps_taken++;
		bool accepted = false;
		float accepted_scale = 1.f;
		float best_loss = cur_loss;
		bool used_gd_fallback = false;

		if (config->max_backtracks <= 0)
		{
			applyStep(trial_pos, cur_pos, dir_adam, n, config->learning_rate, config->max_vertex_step);
			const bool need_grad = (s + 1 < config->steps);
			float trial_loss = evalAt(trial_pos, trial_snap_ptrs, trial_snap_cptrs, need_grad);
			if (std::isfinite(trial_loss))
			{
				cur_pos.swap(trial_pos);
				cur_snaps.swap(trial_snaps);
				cur_snap_ptrs.swap(trial_snap_ptrs);
				cur_snap_cptrs.swap(trial_snap_cptrs);
				cur_loss = trial_loss;
				adam_m.swap(next_m);
				adam_v.swap(next_v);
				adam_t = next_t;
				accepted = true;
			}
		}
		else
		{
			auto tryDir = [&](const std::vector<float>& dir) -> bool {
				float scale = 1.f;
				for (int b = 0; b <= config->max_backtracks; ++b)
				{
					applyStep(trial_pos, cur_pos, dir, n, config->learning_rate * scale, config->max_vertex_step);
					float trial_loss = evalAt(trial_pos, trial_snap_ptrs, trial_snap_cptrs, false);
					if (std::isfinite(trial_loss) && trial_loss < cur_loss)
					{
						best_loss = trial_loss;
						accepted_scale = scale;
						return true;
					}
					scale *= 0.5f;
				}
				return false;
			};

			accepted = tryDir(dir_adam);
			if (!accepted)
			{
				accepted = tryDir(dir_gd);
				used_gd_fallback = accepted;
			}

			if (accepted)
			{
				cur_pos.swap(trial_pos);
				cur_snaps.swap(trial_snaps);
				cur_snap_ptrs.swap(trial_snap_ptrs);
				cur_snap_cptrs.swap(trial_snap_cptrs);
				cur_loss = best_loss;
				if (used_gd_fallback)
				{
					std::fill(adam_m.begin(), adam_m.end(), 0.f);
					std::fill(adam_v.begin(), adam_v.end(), 0.f);
					adam_t = 0;
				}
				else
				{
					adam_m.swap(next_m);
					adam_v.swap(next_v);
					adam_t = next_t;
				}
				if (s + 1 < config->steps)
					cur_loss = evalAt(cur_pos, cur_snap_ptrs, cur_snap_cptrs, true);
			}
		}

		if (accepted)
			stats.steps_accepted++;
		stats.loss_final = cur_loss;

		if (config->on_step)
			config->on_step(config->on_step_context, s, cur_loss, accepted ? accepted_scale : 0.f, accepted ? 1 : 0);

		if (!accepted)
			break;
	}

	std::memcpy(base_positions, cur_pos.data(), n * 3 * sizeof(float));

	if (config->replay_parents && snapshots)
	{
		for (size_t i = 0; i < group_count; ++i)
			if (snapshots[i])
				std::memcpy(snapshots[i], cur_snaps[i].data(), n * 3 * sizeof(float));
	}

	double sum_sq = 0.0;
	float max_disp = 0.f;
	for (size_t v = 0; v < n; ++v)
	{
		float dx = cur_pos[3 * v + 0] - initial_pos[3 * v + 0];
		float dy = cur_pos[3 * v + 1] - initial_pos[3 * v + 1];
		float dz = cur_pos[3 * v + 2] - initial_pos[3 * v + 2];
		float d2 = dx * dx + dy * dy + dz * dz;
		float d = sqrtf(d2);
		if (d > max_disp)
			max_disp = d;
		sum_sq += double(d2);
	}
	stats.max_vertex_displacement = max_disp;
	stats.rms_vertex_displacement = float(sqrt(sum_sq / double(n)));
	return stats;
}
