// SPDX-License-Identifier: MIT
// Persistent grow-only device memory workspace and CUB / emulator primitives.

#pragma once

#include "device.cuh"

#include <algorithm>
#include <cstdio>

#ifndef DIFFSIMP_CUDA_EMULATE
#include <cub/cub.cuh>
#endif

namespace diffsimp_cuda
{

struct DevMem
{
	void* p;
	size_t cap;

	DevMem()
	    : p(0)
	    , cap(0)
	{
	}

	~DevMem()
	{
		reset();
	}

	void reset()
	{
		if (p)
		{
#ifndef DIFFSIMP_CUDA_EMULATE
			cudaError_t err = cudaFree(p);
			if (err == cudaErrorCudartUnloading)
				cudaGetLastError();
#else
			cudaFree(p);
#endif
		}
		p = 0;
		cap = 0;
	}

	bool ensure(size_t bytes)
	{
		if (bytes <= cap && (p || bytes == 0))
			return true;
		reset();
		if (bytes == 0)
			return true;
		cudaError_t err = cudaMalloc(&p, bytes);
		if (err != cudaSuccess || !p)
		{
			p = 0;
			cap = 0;
			std::fprintf(stderr, "diffsimp CUDA alloc: %s\n", cudaGetErrorString(err));
			return false;
		}
		cap = bytes;
		return true;
	}

	DevMem(const DevMem&) = delete;
	DevMem& operator=(const DevMem&) = delete;
};

inline bool launch_ok()
{
	const cudaError_t err = diffsimp_launch_status();
	if (err == cudaSuccess)
		return true;
	std::fprintf(stderr, "diffsimp CUDA: %s\n", cudaGetErrorString(err));
	return false;
}

inline bool sync_ok()
{
	const cudaError_t err = diffsimp_cuda_sync();
	if (err == cudaSuccess)
		return true;
	std::fprintf(stderr, "diffsimp CUDA sync: %s\n", cudaGetErrorString(err));
	return false;
}

inline bool copy_up(DevMem* buf, const void* src, size_t bytes)
{
	if (!buf->ensure(bytes))
		return false;
	if (bytes == 0)
		return true;
	const cudaError_t err = cudaMemcpyAsync(buf->p, src, bytes, cudaMemcpyHostToDevice, 0);
	if (err != cudaSuccess)
	{
		std::fprintf(stderr, "diffsimp CUDA copy: %s\n", cudaGetErrorString(err));
		return false;
	}
	return true;
}

inline bool copy_down(void* dst, DevMem* buf, size_t bytes)
{
	if (bytes == 0)
		return true;
	if (!launch_ok())
		return false;
	const cudaError_t err = cudaMemcpy(dst, buf->p, bytes, cudaMemcpyDeviceToHost);
	if (err != cudaSuccess)
	{
		std::fprintf(stderr, "diffsimp CUDA copy: %s\n", cudaGetErrorString(err));
		return false;
	}
	return true;
}

inline bool copy_d2d(DevMem* dst, const DevMem* src, size_t bytes)
{
	if (!dst->ensure(bytes))
		return false;
	if (bytes == 0)
		return true;
	const cudaError_t err = cudaMemcpyAsync(dst->p, src->p, bytes, cudaMemcpyDeviceToDevice, 0);
	if (err != cudaSuccess)
	{
		std::fprintf(stderr, "diffsimp CUDA copy d2d: %s\n", cudaGetErrorString(err));
		return false;
	}
	return true;
}

inline bool memset_bytes(DevMem* buf, int val, size_t bytes)
{
	if (!buf->ensure(bytes))
		return false;
	if (bytes == 0)
		return true;
	const cudaError_t err = cudaMemsetAsync(buf->p, val, bytes, 0);
	if (err != cudaSuccess)
	{
		std::fprintf(stderr, "diffsimp CUDA memset: %s\n", cudaGetErrorString(err));
		return false;
	}
	return true;
}

inline bool gpu_sort_keys_u64(
    DevMem* temp,
    const unsigned long long* d_in,
    unsigned long long* d_out,
    size_t n,
    int begin_bit = 0,
    int end_bit = 64)
{
	if (n == 0)
		return true;
#ifdef DIFFSIMP_CUDA_EMULATE
	(void)temp;
	(void)begin_bit;
	(void)end_bit;
	std::copy(d_in, d_in + n, d_out);
	std::sort(d_out, d_out + n);
	return true;
#else
	size_t temp_bytes = 0;
	cudaError_t err = cub::DeviceRadixSort::SortKeys(nullptr, temp_bytes, d_in, d_out, n, begin_bit, end_bit);
	if (err != cudaSuccess)
		return false;
	if (!temp->ensure(temp_bytes ? temp_bytes : 1))
		return false;
	err = cub::DeviceRadixSort::SortKeys(temp->p, temp_bytes, d_in, d_out, n, begin_bit, end_bit);
	if (err != cudaSuccess)
	{
		std::fprintf(stderr, "diffsimp CUB sort: %s\n", cudaGetErrorString(err));
		return false;
	}
	return true;
#endif
}

inline bool gpu_unique_u64(
    DevMem* temp,
    const unsigned long long* d_in,
    unsigned long long* d_out,
    unsigned int* d_num_out,
    size_t n)
{
	if (n == 0)
	{
		const unsigned int zero = 0;
		return cudaMemcpyAsync(d_num_out, &zero, sizeof(zero), cudaMemcpyHostToDevice, 0) == cudaSuccess;
	}
#ifdef DIFFSIMP_CUDA_EMULATE
	(void)temp;
	unsigned long long* end_ptr = std::unique_copy(d_in, d_in + n, d_out);
	*d_num_out = static_cast<unsigned int>(end_ptr - d_out);
	return true;
#else
	size_t temp_bytes = 0;
	cudaError_t err = cub::DeviceSelect::Unique(nullptr, temp_bytes, d_in, d_out, d_num_out, n);
	if (err != cudaSuccess)
		return false;
	if (!temp->ensure(temp_bytes ? temp_bytes : 1))
		return false;
	err = cub::DeviceSelect::Unique(temp->p, temp_bytes, d_in, d_out, d_num_out, n);
	if (err != cudaSuccess)
	{
		std::fprintf(stderr, "diffsimp CUB unique: %s\n", cudaGetErrorString(err));
		return false;
	}
	return true;
#endif
}

inline bool gpu_flagged_u64(
    DevMem* temp,
    const unsigned long long* d_in,
    const unsigned char* d_flags,
    unsigned long long* d_out,
    unsigned int* d_num_out,
    size_t n)
{
	if (n == 0)
	{
		const unsigned int zero = 0;
		return cudaMemcpyAsync(d_num_out, &zero, sizeof(zero), cudaMemcpyHostToDevice, 0) == cudaSuccess;
	}
#ifdef DIFFSIMP_CUDA_EMULATE
	(void)temp;
	unsigned int out_n = 0;
	for (size_t i = 0; i < n; ++i)
	{
		if (d_flags[i])
			d_out[out_n++] = d_in[i];
	}
	*d_num_out = out_n;
	return true;
#else
	size_t temp_bytes = 0;
	cudaError_t err = cub::DeviceSelect::Flagged(nullptr, temp_bytes, d_in, d_flags, d_out, d_num_out, n);
	if (err != cudaSuccess)
		return false;
	if (!temp->ensure(temp_bytes ? temp_bytes : 1))
		return false;
	err = cub::DeviceSelect::Flagged(temp->p, temp_bytes, d_in, d_flags, d_out, d_num_out, n);
	if (err != cudaSuccess)
	{
		std::fprintf(stderr, "diffsimp CUB flagged: %s\n", cudaGetErrorString(err));
		return false;
	}
	return true;
#endif
}

inline bool gpu_exclusive_sum_u32(
    DevMem* temp,
    const unsigned int* d_in,
    unsigned int* d_out,
    size_t n)
{
	if (n == 0)
		return true;
#ifdef DIFFSIMP_CUDA_EMULATE
	(void)temp;
	unsigned int acc = 0;
	for (size_t i = 0; i < n; ++i)
	{
		unsigned int v = d_in[i];
		d_out[i] = acc;
		acc += v;
	}
	return true;
#else
	size_t temp_bytes = 0;
	cudaError_t err = cub::DeviceScan::ExclusiveSum(nullptr, temp_bytes, d_in, d_out, n);
	if (err != cudaSuccess)
		return false;
	if (!temp->ensure(temp_bytes ? temp_bytes : 1))
		return false;
	err = cub::DeviceScan::ExclusiveSum(temp->p, temp_bytes, d_in, d_out, n);
	if (err != cudaSuccess)
	{
		std::fprintf(stderr, "diffsimp CUB scan: %s\n", cudaGetErrorString(err));
		return false;
	}
	return true;
#endif
}

inline bool gpu_reduce_sum_u32(
    DevMem* temp,
    const unsigned int* d_in,
    unsigned int* d_out,
    size_t n)
{
	if (n == 0)
	{
		const unsigned int zero = 0;
		return cudaMemcpyAsync(d_out, &zero, sizeof(zero), cudaMemcpyHostToDevice, 0) == cudaSuccess;
	}
#ifdef DIFFSIMP_CUDA_EMULATE
	(void)temp;
	unsigned int acc = 0;
	for (size_t i = 0; i < n; ++i)
		acc += d_in[i];
	*d_out = acc;
	return true;
#else
	size_t temp_bytes = 0;
	cudaError_t err = cub::DeviceReduce::Sum(nullptr, temp_bytes, d_in, d_out, n);
	if (err != cudaSuccess)
		return false;
	if (!temp->ensure(temp_bytes ? temp_bytes : 1))
		return false;
	err = cub::DeviceReduce::Sum(temp->p, temp_bytes, d_in, d_out, n);
	if (err != cudaSuccess)
	{
		std::fprintf(stderr, "diffsimp CUB reduce: %s\n", cudaGetErrorString(err));
		return false;
	}
	return true;
#endif
}

} // namespace diffsimp_cuda
