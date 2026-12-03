// SPDX-License-Identifier: MIT

#include "test_harness.h"
#include "diffsimp.h"

TEST(diffsimp_header_compiles)
{
	CHECK(kDiffsimpTau1 > 0.f);
	CHECK_NEAR(kDiffsimpTauScale * kDiffsimpTauScale, 10.0, 1e-5);
}