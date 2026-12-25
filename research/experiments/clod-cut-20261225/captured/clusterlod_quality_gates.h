// Shared no-regression quality-gate constants and helpers for cluster LOD
// research tools (hierarchy search, bake checks, clusterlod_diffsimp_test).
// Built only behind MESHOPT_BUILD_DIFFSIMP; does not change product defaults.
//
// Gate IDs (reject_reason prefixes):
//   dagOk:         parent simplified.error >= children; finite errors; terminals exist
//   seamsUnmoved:  locked/seam vertices stay fixed (DiffSimp/hook bakes only)
//   stuck_rate:    FLT_MAX groups excluding the final root terminal vs default bake
//   iou:           appearance IoU floor
//   depth_mae:     appearance depth MAE floor
//   normal_deg:    appearance normal-degree floor
//   appearance:    missing floors / combined appearance failure
//   hausdorff:     optional depth-matched Hausdorff floor (skip if floors omit it)
#pragma once

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stddef.h>

#include <string>
#include <vector>

static const double kQualityGateIouSlack = 1e-4;
static const double kQualityGateDepthSlack = 1e-5;
static const double kQualityGateNormalSlack = 1e-3;
static const double kQualityGateHausdorffAbsSlack = 1e-4;
static const double kQualityGateHausdorffRelSlack = 0.01; // 1%
static const double kQualityGateStuckRateSlack = 0.05;
static const int kQualityGateStuckCountSlack = 2;

static const char kQualityGateDagOk[] = "dagOk";
static const char kQualityGateSeamsUnmoved[] = "seamsUnmoved";
static const char kQualityGateStuckRate[] = "stuck_rate";
static const char kQualityGateIou[] = "iou";
static const char kQualityGateDepthMae[] = "depth_mae";
static const char kQualityGateNormalDeg[] = "normal_deg";
static const char kQualityGateAppearance[] = "appearance";
static const char kQualityGateHausdorff[] = "hausdorff";

struct QualityGateStuckStats
{
	int stuck_groups;   // FLT_MAX groups excluding the last (root) group
	int nonroot_groups; // max(0, n-1)
	int total_groups;
	int root_terminal; // 1 if last group has error == FLT_MAX
	double stuck_rate; // stuck_groups / max(1, nonroot_groups)
};

struct QualityGateClusterView
{
	int refined;
	const unsigned int* indices;
	size_t index_count;
};

struct QualityGateGroupView
{
	int depth;
	float error;
	int snapshot; // -1 if the group published no positions
	const QualityGateClusterView* clusters;
	size_t cluster_count;
};

// The last emitted group is the DAG root: clodBuild always marks it FLT_MAX.
// Count earlier FLT_MAX groups as stuck (simplification did not meet threshold).
inline QualityGateStuckStats qualityGateStuckStats(const float* errors, size_t n)
{
	QualityGateStuckStats s = {};
	s.total_groups = int(n);
	if (n == 0)
		return s;
	s.nonroot_groups = int(n - 1);
	s.root_terminal = errors[n - 1] == FLT_MAX ? 1 : 0;
	int stuck = 0;
	for (size_t i = 0; i + 1 < n; ++i)
		if (errors[i] == FLT_MAX)
			stuck++;
	s.stuck_groups = stuck;
	s.stuck_rate = double(stuck) / double(s.nonroot_groups > 0 ? s.nonroot_groups : 1);
	return s;
}

// Reject if BOTH the rate and absolute-count caps are exceeded vs the default
// clodDefaultConfig(128) bake for the same mesh/method. Default vs itself never
// rejects (comparisons are strict >).
inline bool qualityGateStuckRejects(const QualityGateStuckStats& cand, const QualityGateStuckStats& baseline, std::string* reason)
{
	const bool rate_fail = cand.stuck_rate > baseline.stuck_rate + kQualityGateStuckRateSlack;
	const bool count_fail = cand.stuck_groups > baseline.stuck_groups + kQualityGateStuckCountSlack;
	if (!(rate_fail && count_fail))
		return false;
	if (reason)
	{
		char buf[320];
		snprintf(buf, sizeof(buf),
		    "stuck_rate: rate %.4f > default %.4f + %.2f and count %d > default %d + %d",
		    cand.stuck_rate, baseline.stuck_rate, kQualityGateStuckRateSlack,
		    cand.stuck_groups, baseline.stuck_groups, kQualityGateStuckCountSlack);
		*reason = buf;
	}
	return true;
}

inline bool qualityGateIouOk(double value, double floor_iou)
{
	return value >= floor_iou - kQualityGateIouSlack;
}

inline bool qualityGateDepthMaeOk(double value, double floor_depth)
{
	return value <= floor_depth + kQualityGateDepthSlack;
}

inline bool qualityGateNormalDegOk(double value, double floor_normal)
{
	return value <= floor_normal + kQualityGateNormalSlack;
}

// Discovery-only Q1 depth/normal axes (official Q0 helpers above stay at 1× floors).
// Spec §03: grid of original tolerance, 2× and 4×. Primary interpretation is
// floor-relative: cand <= floor * mult + additive_gate_slack.
// mult=1 matches the official floor (+ numeric slack); mult=2/4 widen discovery.
inline bool qualityGateDepthMaeOkMult(double value, double floor_depth, double slack_mult)
{
	double m = slack_mult > 0.0 ? slack_mult : 1.0;
	return value <= floor_depth * m + kQualityGateDepthSlack;
}

inline bool qualityGateNormalDegOkMult(double value, double floor_normal, double slack_mult)
{
	double m = slack_mult > 0.0 ? slack_mult : 1.0;
	return value <= floor_normal * m + kQualityGateNormalSlack;
}

// Minimum floor-relative multiplier for cand <= floor*m + base_slack.
// Returns 1 when already within the official floor+slack; <1 if under floor.
inline double qualityGateMinFloorMult(double value, double floor, double base_slack)
{
	if (!(floor > 0.0))
	{
		// Zero floors (e.g. some normal floors): fall back to additive mult of base_slack.
		double excess = value - floor;
		if (excess <= base_slack)
			return excess <= 0.0 ? 0.0 : 1.0;
		if (!(base_slack > 0.0))
			return 1e9;
		return excess / base_slack;
	}
	double numer = value - base_slack;
	if (numer <= floor)
		return numer <= 0.0 ? 0.0 : (numer / floor);
	return numer / floor;
}

// Legacy additive-only mult (cand <= floor + m*slack); kept for calibration diagnostics.
inline double qualityGateMinSlackMult(double value, double floor, double base_slack)
{
	double excess = value - floor;
	if (excess <= 0.0)
		return 0.0;
	if (!(base_slack > 0.0))
		return excess > 0.0 ? 1e9 : 0.0;
	return excess / base_slack;
}

inline double qualityGateHausdorffSlack(double floor_h)
{
	double rel = kQualityGateHausdorffRelSlack * (floor_h < 0.0 ? -floor_h : floor_h);
	return rel > kQualityGateHausdorffAbsSlack ? rel : kQualityGateHausdorffAbsSlack;
}

inline bool qualityGateHausdorffOk(double value, double floor_h)
{
	return value <= floor_h + qualityGateHausdorffSlack(floor_h);
}

// Same checks as research/clusterlod_bake.cpp dagOk.
inline bool qualityGateDagOk(const QualityGateGroupView* groups, size_t n, std::string* reason)
{
	bool any_terminal = false;
	bool any_nonterminal = false;
	for (size_t g = 0; g < n; ++g)
	{
		float err = groups[g].error;
		if (err == FLT_MAX)
			any_terminal = true;
		else if (!(err >= 0.f && err < FLT_MAX))
		{
			if (reason)
			{
				char buf[192];
				snprintf(buf, sizeof(buf), "dagOk: group %zu error is not finite (%g)", g, err);
				*reason = buf;
			}
			return false;
		}
		else
			any_nonterminal = true;

		for (size_t c = 0; c < groups[g].cluster_count; ++c)
		{
			int refined = groups[g].clusters[c].refined;
			if (refined == -1)
				continue;
			if (refined < 0 || refined >= int(g))
			{
				if (reason)
				{
					char buf[192];
					snprintf(buf, sizeof(buf), "dagOk: group %zu cluster %zu refined %d is not an earlier group", g, c, refined);
					*reason = buf;
				}
				return false;
			}
			if (err != FLT_MAX && err < groups[size_t(refined)].error)
			{
				if (reason)
				{
					char buf[192];
					snprintf(buf, sizeof(buf), "dagOk: group %zu error %g < child %d error %g", g, err, refined, groups[size_t(refined)].error);
					*reason = buf;
				}
				return false;
			}
		}
	}
	if (!any_terminal || !any_nonterminal)
	{
		if (reason)
		{
			char buf[192];
			snprintf(buf, sizeof(buf), "dagOk: missing terminal or non-terminal groups (groups=%zu)", n);
			*reason = buf;
		}
		return false;
	}
	return true;
}

// Same checks as research/clusterlod_bake.cpp seamsUnmoved. Call for DiffSimp/hook
// bakes only; stock publishes no snapshots and is treated as pass by the caller.
inline bool qualityGateSeamsUnmoved(const QualityGateGroupView* groups, size_t n, size_t vertex_count,
    const std::vector<std::vector<float>>& snapshots, const float* original, std::string* reason)
{
	int max_depth = 0;
	for (size_t g = 0; g < n; ++g)
		if (groups[g].depth > max_depth)
			max_depth = groups[g].depth;

	// Groups publish their pre-hook snapshots, so the last group of depth-1
	// does not yet include its own interior vertex moves; the first group of
	// depth starts from the true post-(depth-1) positions.
	std::vector<const std::vector<float>*> level_start(size_t(max_depth) + 1, NULL);
	for (size_t g = 0; g < n; ++g)
	{
		int d = groups[g].depth;
		if (groups[g].snapshot >= 0 && size_t(groups[g].snapshot) < snapshots.size() && !level_start[size_t(d)])
			level_start[size_t(d)] = &snapshots[size_t(groups[g].snapshot)];
	}

	for (int depth = 0; depth <= max_depth; ++depth)
	{
		const float* incoming = NULL;
		if (depth == 0)
			incoming = original;
		else if (level_start[size_t(depth)])
			incoming = level_start[size_t(depth)]->data();
		if (!incoming)
		{
			if (reason)
			{
				char buf[128];
				snprintf(buf, sizeof(buf), "seamsUnmoved: missing positions for depth %d", depth);
				*reason = buf;
			}
			return false;
		}

		std::vector<int> group_hits(vertex_count, 0);
		for (size_t g = 0; g < n; ++g)
		{
			if (groups[g].depth != depth || groups[g].snapshot < 0)
				continue;
			std::vector<unsigned char> seen(vertex_count, 0);
			for (size_t c = 0; c < groups[g].cluster_count; ++c)
			{
				const QualityGateClusterView& cluster = groups[g].clusters[c];
				for (size_t i = 0; i < cluster.index_count; ++i)
				{
					unsigned int v = cluster.indices[i];
					if (v >= vertex_count || seen[v])
						continue;
					seen[v] = 1;
					group_hits[v]++;
				}
			}
		}

		for (size_t g = 0; g < n; ++g)
		{
			if (groups[g].depth != depth || groups[g].snapshot < 0)
				continue;
			if (size_t(groups[g].snapshot) >= snapshots.size())
			{
				if (reason)
				{
					char buf[128];
					snprintf(buf, sizeof(buf), "seamsUnmoved: missing positions for depth %d", depth);
					*reason = buf;
				}
				return false;
			}
			const std::vector<float>& snap = snapshots[size_t(groups[g].snapshot)];
			std::vector<unsigned char> seen(vertex_count, 0);
			for (size_t c = 0; c < groups[g].cluster_count; ++c)
			{
				const QualityGateClusterView& cluster = groups[g].clusters[c];
				for (size_t i = 0; i < cluster.index_count; ++i)
				{
					unsigned int v = cluster.indices[i];
					if (v >= vertex_count || seen[v] || group_hits[v] < 2)
						continue;
					seen[v] = 1;
					if (snap[v * 3 + 0] != incoming[v * 3 + 0] ||
					    snap[v * 3 + 1] != incoming[v * 3 + 1] ||
					    snap[v * 3 + 2] != incoming[v * 3 + 2])
					{
						if (reason)
						{
							char buf[128];
							snprintf(buf, sizeof(buf), "seamsUnmoved: locked seam vertex %u moved at depth %d", v, depth);
							*reason = buf;
						}
						return false;
					}
				}
			}
		}
	}
	return true;
}
