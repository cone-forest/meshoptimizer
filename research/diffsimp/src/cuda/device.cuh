// SPDX-License-Identifier: MIT
// Device vocabulary shared by nvcc and the CPU emulator.
// Emulation (DIFFSIMP_CUDA_EMULATE) maps launches onto one host thread.
// DIFFSIMP_EMULATE_ORDER = forward (default) | reverse | shuffle.
// shuffle is a fixed-seed permutation of the global thread id.

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#ifdef DIFFSIMP_CUDA_EMULATE

#include <algorithm>
#include <cstdlib>
#include <random>
#include <vector>

struct dim3
{
	unsigned int x, y, z;
	dim3(unsigned int x_ = 1, unsigned int y_ = 1, unsigned int z_ = 1)
		: x(x_)
		, y(y_)
		, z(z_)
	{
	}
};

struct DiffsimpEmulateCoord
{
	dim3 th;
	dim3 bl;
	dim3 bd;
	dim3 gd;
};

inline DiffsimpEmulateCoord& diffsimp_emulate_coord()
{
	thread_local DiffsimpEmulateCoord coord;
	return coord;
}

enum cudaError
{
	cudaSuccess = 0,
	cudaErrorMemoryAllocation = 2,
	cudaErrorCudartUnloading = 4,
	cudaErrorNoDevice = 100,
	cudaErrorUnknown = 999
};

typedef cudaError cudaError_t;

enum cudaMemcpyKind
{
	cudaMemcpyHostToHost = 0,
	cudaMemcpyHostToDevice = 1,
	cudaMemcpyDeviceToHost = 2,
	cudaMemcpyDeviceToDevice = 3
};

inline const char* cudaGetErrorString(cudaError_t err)
{
	if (err == cudaSuccess)
		return "success";
	if (err == cudaErrorMemoryAllocation)
		return "out of memory";
	if (err == cudaErrorNoDevice)
		return "no CUDA device";
	return "CUDA emulator error";
}

inline cudaError_t cudaMalloc(void** ptr, size_t bytes)
{
	if (!ptr)
		return cudaErrorUnknown;
	if (bytes == 0)
	{
		*ptr = 0;
		return cudaSuccess;
	}
	*ptr = std::malloc(bytes);
	return *ptr ? cudaSuccess : cudaErrorMemoryAllocation;
}

inline cudaError_t cudaFree(void* ptr)
{
	std::free(ptr);
	return cudaSuccess;
}

inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t bytes, cudaMemcpyKind)
{
	if (bytes == 0)
		return cudaSuccess;
	std::memcpy(dst, src, bytes);
	return cudaSuccess;
}

inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t bytes, cudaMemcpyKind, void* = 0)
{
	if (bytes == 0)
		return cudaSuccess;
	std::memcpy(dst, src, bytes);
	return cudaSuccess;
}

inline cudaError_t cudaMemset(void* dst, int value, size_t bytes)
{
	if (bytes == 0)
		return cudaSuccess;
	std::memset(dst, value, bytes);
	return cudaSuccess;
}

inline cudaError_t cudaMemsetAsync(void* dst, int value, size_t bytes, void* = 0)
{
	if (bytes == 0)
		return cudaSuccess;
	std::memset(dst, value, bytes);
	return cudaSuccess;
}

inline cudaError_t cudaDeviceSynchronize(void)
{
	return cudaSuccess;
}

inline cudaError_t cudaGetLastError(void)
{
	return cudaSuccess;
}

inline int atomicAdd(int* addr, int val)
{
	int old = *addr;
	*addr = old + val;
	return old;
}

inline unsigned int atomicAdd(unsigned int* addr, unsigned int val)
{
	unsigned int old = *addr;
	*addr = old + val;
	return old;
}

inline unsigned long long atomicAdd(unsigned long long* addr, unsigned long long val)
{
	unsigned long long old = *addr;
	*addr = old + val;
	return old;
}

inline float atomicAdd(float* addr, float val)
{
	float old = *addr;
	*addr = old + val;
	return old;
}

inline int atomicMin(int* addr, int val)
{
	int old = *addr;
	if (val < old)
		*addr = val;
	return old;
}

inline unsigned int atomicMin(unsigned int* addr, unsigned int val)
{
	unsigned int old = *addr;
	if (val < old)
		*addr = val;
	return old;
}

inline unsigned long long atomicMin(unsigned long long* addr, unsigned long long val)
{
	unsigned long long old = *addr;
	if (val < old)
		*addr = val;
	return old;
}

inline int atomicMax(int* addr, int val)
{
	int old = *addr;
	if (val > old)
		*addr = val;
	return old;
}

inline unsigned int atomicMax(unsigned int* addr, unsigned int val)
{
	unsigned int old = *addr;
	if (val > old)
		*addr = val;
	return old;
}

inline unsigned long long atomicMax(unsigned long long* addr, unsigned long long val)
{
	unsigned long long old = *addr;
	if (val > old)
		*addr = val;
	return old;
}

inline unsigned int atomicCAS(unsigned int* addr, unsigned int compare, unsigned int val)
{
	unsigned int old = *addr;
	if (old == compare)
		*addr = val;
	return old;
}

inline unsigned long long atomicCAS(unsigned long long* addr, unsigned long long compare, unsigned long long val)
{
	unsigned long long old = *addr;
	if (old == compare)
		*addr = val;
	return old;
}

// -1: honour DIFFSIMP_EMULATE_ORDER. Otherwise 0, 1 or 2.
inline int& diffsimp_emulate_order_slot()
{
	static int slot = -1;
	return slot;
}

inline int diffsimp_emulate_current_order()
{
	int slot = diffsimp_emulate_order_slot();
	if (slot >= 0)
		return slot;
	const char* env = std::getenv("DIFFSIMP_EMULATE_ORDER");
	if (!env || std::strcmp(env, "forward") == 0)
		return 0;
	if (std::strcmp(env, "reverse") == 0)
		return 1;
	if (std::strcmp(env, "shuffle") == 0)
		return 2;
	return 0;
}

inline dim3 diffsimp_as_dim3(dim3 v)
{
	return v;
}

template <typename T>
inline dim3 diffsimp_as_dim3(T n)
{
	return dim3(static_cast<unsigned int>(n), 1u, 1u);
}

template <typename Kernel, typename... Args>
inline void diffsimp_emulate_launch(Kernel kernel, dim3 grid, dim3 block, Args... args)
{
	const unsigned int gx = grid.x ? grid.x : 1u;
	const unsigned int gy = grid.y ? grid.y : 1u;
	const unsigned int gz = grid.z ? grid.z : 1u;
	const unsigned int bx = block.x ? block.x : 1u;
	const unsigned int by = block.y ? block.y : 1u;
	const unsigned int bz = block.z ? block.z : 1u;
	const unsigned int threads_per_block = bx * by * bz;
	const unsigned int blocks = gx * gy * gz;
	const unsigned int total = blocks * threads_per_block;

	std::vector<unsigned int> ids(total);
	for (unsigned int i = 0; i < total; ++i)
		ids[i] = i;

	const int mode = diffsimp_emulate_current_order();
	if (mode == 1)
	{
		std::reverse(ids.begin(), ids.end());
	}
	else if (mode == 2)
	{
		unsigned int rng = 0xD1FF51E5u;
		for (unsigned int i = total; i > 1u; --i)
		{
			rng = rng * 1664525u + 1013904223u;
			unsigned int j = rng % i;
			std::swap(ids[i - 1u], ids[j]);
		}
	}

	DiffsimpEmulateCoord& coord = diffsimp_emulate_coord();
	coord.bd = block;
	coord.gd = grid;
	coord.bd.x = bx;
	coord.bd.y = by;
	coord.bd.z = bz;
	coord.gd.x = gx;
	coord.gd.y = gy;
	coord.gd.z = gz;

	for (unsigned int n = 0; n < total; ++n)
	{
		const unsigned int id = ids[n];
		const unsigned int block_linear = id / threads_per_block;
		const unsigned int thread_linear = id % threads_per_block;
		coord.bl.x = block_linear % gx;
		coord.bl.y = (block_linear / gx) % gy;
		coord.bl.z = block_linear / (gx * gy);
		coord.th.x = thread_linear % bx;
		coord.th.y = (thread_linear / bx) % by;
		coord.th.z = thread_linear / (bx * by);
		kernel(args...);
	}
}

#define threadIdx (diffsimp_emulate_coord().th)
#define blockIdx (diffsimp_emulate_coord().bl)
#define blockDim (diffsimp_emulate_coord().bd)
#define gridDim (diffsimp_emulate_coord().gd)

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline

#define DIFFSIMP_LAUNCH(kernel, grid, block, ...) \
	diffsimp_emulate_launch(kernel, diffsimp_as_dim3(grid), diffsimp_as_dim3(block), __VA_ARGS__)

#else

#include <cuda_runtime.h>

#ifdef min
#undef min
#endif
#ifdef max
#undef max
#endif

inline dim3 diffsimp_as_dim3(dim3 v)
{
	return v;
}

template <typename T>
inline dim3 diffsimp_as_dim3(T n)
{
	return dim3(static_cast<unsigned int>(n), 1u, 1u);
}

#define DIFFSIMP_LAUNCH(kernel, grid, block, ...) \
	do \
	{ \
		kernel<<<grid, block>>>(__VA_ARGS__); \
		cudaError_t diffsimp_launch_err_ = cudaGetLastError(); \
		if (diffsimp_launch_err_ != cudaSuccess) \
			diffsimp_note_launch_error(diffsimp_launch_err_); \
	} while (0)

#endif

inline cudaError_t& diffsimp_launch_status()
{
	static cudaError_t err = cudaSuccess;
	return err;
}

inline void diffsimp_note_launch_error(cudaError_t err)
{
	if (err != cudaSuccess && diffsimp_launch_status() == cudaSuccess)
		diffsimp_launch_status() = err;
}

inline void diffsimp_clear_launch_error()
{
	diffsimp_launch_status() = cudaSuccess;
}

inline cudaError_t diffsimp_cuda_sync()
{
#ifdef DIFFSIMP_CUDA_EMULATE
	return diffsimp_launch_status();
#else
	if (diffsimp_launch_status() == cudaSuccess)
	{
		cudaError_t err = cudaDeviceSynchronize();
		if (err != cudaSuccess)
			diffsimp_note_launch_error(err);
	}
	return diffsimp_launch_status();
#endif
}
