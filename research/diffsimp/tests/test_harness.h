// SPDX-License-Identifier: MIT

#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct TestStats
{
	int checks;
	int failures;
};

inline TestStats& testStats()
{
	static TestStats stats;
	return stats;
}

#define CHECK(cond) \
	do \
	{ \
		testStats().checks++; \
		if (!(cond)) \
		{ \
			std::fprintf(stderr, "CHECK failed %s:%d: %s\n", __FILE__, __LINE__, #cond); \
			testStats().failures++; \
		} \
	} while (0)

#define CHECK_NEAR(a, b, eps) \
	do \
	{ \
		double _va = double(a); \
		double _vb = double(b); \
		double _eps = double(eps); \
		CHECK(std::fabs(_va - _vb) <= _eps); \
		if (std::fabs(_va - _vb) > _eps) \
			std::fprintf(stderr, "    values: %g vs %g (eps %g)\n", _va, _vb, _eps); \
	} while (0)

inline float relL2(const float* a, const float* b, int n)
{
	double num = 0.0, den = 0.0;
	for (int i = 0; i < n; ++i)
	{
		double d = double(a[i]) - double(b[i]);
		num += d * d;
		den += double(b[i]) * double(b[i]);
	}
	if (den == 0.0)
		return float(std::sqrt(num));
	return float(std::sqrt(num / den));
}

struct TestCase
{
	const char* name;
	void (*fn)();
};

inline std::vector<TestCase>& testRegistry()
{
	static std::vector<TestCase> registry;
	return registry;
}

struct TestRegister
{
	TestRegister(const char* name, void (*fn)())
	{
		TestCase t;
		t.name = name;
		t.fn = fn;
		testRegistry().push_back(t);
	}
};

#define TEST(name) \
	static void name(); \
	static TestRegister register_##name(#name, name); \
	static void name()
