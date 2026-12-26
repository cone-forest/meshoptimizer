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

// Depth-0 dry-run of one group assignment. Matches the edited bake's first
// clusterize, lock, and simplify pass. Does not build coarser levels.
struct Depth0GroupDry
{
	int group;
	int input_tris;
	int output_tris;
	int terminal;
	float center[3];
	float radius;
	float error;
};

struct Depth0DryResult
{
	std::vector<Depth0GroupDry> groups;
	std::vector<int> affected; // membership change plus lock neighbors
	int lock_count;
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

// Bake with the edited-path cluster order even when the assignment is unchanged.
// Used to confirm that an identity regroup reproduces stock.
LodBake regroupBakeAssigned(const MeshInput& mesh, const clodConfig& config, const std::vector<int>& group_of, std::string* error);

// Dry-run depth-0 simplify for one assignment. stock_groups supplies the
// pre-edit patch used to mark affected groups and lock neighbors.
bool regroupDryRunDepth0(const MeshInput& mesh, const clodConfig& config, const LodBake& depth0, const std::vector<int>& group_of, const Depth0DryResult* stock, Depth0DryResult* out, std::string* error);

// Bake a constructed depth-0 assignment. Unlike regroupBakeAssigned, this
// accepts stock-like partitions that the one-step move graph would reject.
LodBake regroupBakePartition(const MeshInput& mesh, const clodConfig& config, const std::vector<int>& group_of, std::string* error);

// Same bake, reusing a captured depth-0 partition so clusterization is charged once.
LodBake regroupBakeCapturedPartition(const MeshInput& mesh, const clodConfig& config, const LodBake& depth0, const std::vector<int>& group_of, std::string* error);

enum PartitionBuildMethod
{
	PartitionBuildActivation = 0,
	PartitionBuildSpatial = 1,
	PartitionBuildShared = 2
};

struct PartitionBuildResult
{
	std::vector<int> group_of;
	int group_count;
	double score;
	double construct_ms;
	int simplify_calls;
	int matches_stock;
};

// Grow a depth-0 partition with the same group-size multiset as stock.
// Activation scores each candidate group by expected drawn triangles after simplify.
bool regroupBuildPartition(const MeshInput& mesh, const clodConfig& config, const LodBake& depth0, int method, PartitionBuildResult* out, std::string* error);
