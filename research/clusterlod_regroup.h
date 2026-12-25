// Research-only depth-0 regrouping around the stock clusterlod baker.
// An empty edit script must reproduce clodBuild. Built behind MESHOPT_BUILD_DIFFSIMP.
#pragma once

#include "clusterlod.h"

#include <stddef.h>

#include <string>
#include <vector>

struct LodCluster
{
	int refined;
	int group;
	unsigned long long stable_id;
	std::vector<unsigned int> indices;
};

struct LodGroup
{
	int depth;
	clodBounds simplified;
	std::vector<LodCluster> clusters;
	int snapshot;
};

struct LodBake
{
	std::vector<LodGroup> groups;
	std::vector<std::vector<float>> snapshots;
	size_t vertex_count;
	std::vector<unsigned long long> depth0_ids;
	std::vector<int> depth0_group;
	int depth0_group_count;
};

enum RegroupKind
{
	RegroupSwap = 0,
	RegroupTransfer = 1
};

struct RegroupEdit
{
	int kind;
	unsigned long long a;
	unsigned long long b;
	int dest_group;
};

struct LegalMove
{
	RegroupEdit edit;
	int group_a;
	int group_b;
	int shared_edges;
	int lock_delta;
	double lock_fraction_delta;
	double bound_growth;
	int size_a;
	int size_b;
	std::string key;
};

struct MeshInput
{
	std::vector<float> positions;
	std::vector<unsigned int> indices;
};

LodBake regroupBakeStock(const MeshInput& mesh, const clodConfig& config);
LodBake regroupBakeEdited(const MeshInput& mesh, const clodConfig& config, const std::vector<RegroupEdit>& edits, std::string* error);

// Depth-0 partition after the stock clusterize/partition pass, with stable IDs.
bool regroupCaptureDepth0(const MeshInput& mesh, const clodConfig& config, LodBake* out, std::string* error);

std::vector<LegalMove> regroupEnumerateMoves(const MeshInput& mesh, const clodConfig& config, const LodBake& depth0);

bool regroupApplyEdits(const LodBake& depth0, const std::vector<RegroupEdit>& edits, std::vector<int>* group_of, std::string* error);

std::string regroupBakeHash(const LodBake& bake);
