// Official Q0 / Q1 appearance labels for the cluster LOD cut study.
// Missing floors return unscored and are excluded from strict selection.
#pragma once

#include "experiments/clod-cut-20261225/captured/clusterlod_quality_gates.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

struct CutGateFloor
{
	int present;
	double iou;
	double depth;
	double normal;
};

struct CutGateSample
{
	double stock_iou;
	double cand_iou;
	double depth;
	double normal;
};

struct CutGateThr
{
	int thr;
	CutGateFloor floor;
	double mean_iou;
	double mean_depth;
	double mean_normal;
	double iou_loss;
	double iou_p95;
	double iou_worst;
	int q0_iou;
	int q0_depth;
	int q0_normal;
	int q1_depth[3];
	int q1_normal[3];
};

struct CutGateResult
{
	std::string disposition; // q0, q1, q1_2x, q1_4x, iou_only, q2, reject, unscored
	int unscored;
	int hard_valid;
	int q0;
	int q1_1x;
	int q1_2x;
	int q1_4x;
	int iou_only;
	int q2;
	std::string reason;
	std::vector<CutGateThr> thresholds;
};

inline double cutGatePercentile(std::vector<double> v, double p)
{
	if (v.empty())
		return 0.0;
	std::sort(v.begin(), v.end());
	double idx = p * double(v.size() - 1);
	size_t i = size_t(idx);
	double f = idx - double(i);
	if (i + 1 < v.size())
		return v[i] * (1.0 - f) + v[i + 1] * f;
	return v[i];
}

inline CutGateThr cutGateSummarizeThr(int thr, const CutGateFloor& floor, const std::vector<CutGateSample>& samples)
{
	CutGateThr out = {};
	out.thr = thr;
	out.floor = floor;
	if (samples.empty())
		return out;
	double iou = 0, depth = 0, normal = 0, stock = 0;
	std::vector<double> losses;
	losses.reserve(samples.size());
	for (const CutGateSample& s : samples)
	{
		iou += s.cand_iou;
		depth += s.depth;
		normal += s.normal;
		stock += s.stock_iou;
		losses.push_back(s.stock_iou - s.cand_iou);
	}
	double n = double(samples.size());
	out.mean_iou = iou / n;
	out.mean_depth = depth / n;
	out.mean_normal = normal / n;
	out.iou_loss = stock / n - out.mean_iou;
	out.iou_p95 = cutGatePercentile(losses, 0.95);
	out.iou_worst = *std::max_element(losses.begin(), losses.end());
	if (floor.present)
	{
		out.q0_iou = qualityGateIouOk(out.mean_iou, floor.iou) ? 1 : 0;
		out.q0_depth = qualityGateDepthMaeOk(out.mean_depth, floor.depth) ? 1 : 0;
		out.q0_normal = qualityGateNormalDegOk(out.mean_normal, floor.normal) ? 1 : 0;
		const double mults[3] = {1.0, 2.0, 4.0};
		for (int i = 0; i < 3; ++i)
		{
			out.q1_depth[i] = qualityGateDepthMaeOkMult(out.mean_depth, floor.depth, mults[i]) ? 1 : 0;
			out.q1_normal[i] = qualityGateNormalDegOkMult(out.mean_normal, floor.normal, mults[i]) ? 1 : 0;
		}
	}
	return out;
}

inline bool cutGateTailsOk(const CutGateThr& thr, double eps)
{
	return thr.iou_p95 <= 2.0 * eps + 1e-12 && thr.iou_worst <= 4.0 * eps + 1e-12;
}

inline CutGateResult cutGateLabel(bool hard_valid, const std::string& hard_reason, const std::vector<CutGateThr>& thresholds, double q1_eps, double q2_eps)
{
	CutGateResult out = {};
	out.hard_valid = hard_valid ? 1 : 0;
	out.thresholds = thresholds;
	out.reason = hard_reason;

	bool missing = thresholds.empty();
	for (const CutGateThr& t : thresholds)
		if (!t.floor.present)
			missing = true;
	if (missing)
	{
		out.unscored = 1;
		out.disposition = "unscored";
		if (out.reason.empty())
			out.reason = "appearance: missing floor";
		return out;
	}

	bool q0 = hard_valid;
	bool q1[3] = {hard_valid, hard_valid, hard_valid};
	bool q2 = hard_valid;
	bool iou_only = hard_valid;
	std::string miss;
	for (const CutGateThr& t : thresholds)
	{
		if (!(t.q0_iou && t.q0_depth && t.q0_normal))
		{
			q0 = false;
			if (!t.q0_iou)
				miss += " iou";
			if (!t.q0_depth)
				miss += " depth";
			if (!t.q0_normal)
				miss += " normal";
		}
		if (!(t.iou_loss <= q1_eps + 1e-12 && cutGateTailsOk(t, q1_eps)))
			iou_only = false;
		for (int i = 0; i < 3; ++i)
		{
			if (!(t.iou_loss <= q1_eps + 1e-12 && cutGateTailsOk(t, q1_eps) && t.q1_depth[i] && t.q1_normal[i]))
				q1[i] = false;
		}
		if (!(t.iou_loss <= q2_eps + 1e-12 && cutGateTailsOk(t, q2_eps)))
			q2 = false;
	}

	out.q0 = q0 ? 1 : 0;
	out.q1_1x = (!q0 && q1[0]) ? 1 : 0;
	out.q1_2x = (!q0 && q1[1]) ? 1 : 0;
	out.q1_4x = (!q0 && q1[2]) ? 1 : 0;
	out.iou_only = (!q0 && !q1[0] && iou_only) ? 1 : 0;
	out.q2 = (!q0 && !q1[0] && q2) ? 1 : 0;

	if (!hard_valid)
		out.disposition = "reject";
	else if (q0)
		out.disposition = "q0";
	else if (q1[0])
		out.disposition = "q1";
	else if (q1[1])
		out.disposition = "q1_2x";
	else if (q1[2])
		out.disposition = "q1_4x";
	else if (iou_only)
		out.disposition = "iou_only";
	else if (q2)
		out.disposition = "q2";
	else
		out.disposition = "reject";

	if (out.reason.empty() && !miss.empty())
		out.reason = "appearance:" + miss;
	return out;
}
