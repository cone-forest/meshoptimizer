// SPDX-License-Identifier: MIT

#include "test_harness.h"
#include <cstdio>

int main()
{
	int ran = 0;
	for (size_t i = 0; i < testRegistry().size(); ++i)
	{
		std::printf("RUN  %s\n", testRegistry()[i].name);
		testRegistry()[i].fn();
		ran++;
	}
	std::printf("%d tests, %d checks, %d failures\n", ran, testStats().checks, testStats().failures);
	return testStats().failures ? 1 : 0;
}