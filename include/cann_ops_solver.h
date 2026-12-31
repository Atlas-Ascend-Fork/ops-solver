/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file cann_ops_solver.h
 * \brief
 */

#pragma once
#ifdef __cplusplus
#include <acl/acl.h>
#else
#include <acl/acl_rt.h>
#endif
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#ifdef __cplusplus
#include <complex>
#endif

#include "cann_ops_solver_common.h"

#ifdef __cplusplus
extern "C"
{
#endif

    /**
     * @brief Query the ops-solver version on Ascend 950PR and Ascend 950DT.
     *
     * No handle, stream or initialized CANN context is required.
     * @param version Writable Host output for major * 1000 + minor * 100 + patch.
     *                The output remains unchanged on failure.
     * @return ACLSOLVER_STATUS_SUCCESS on success, ACLSOLVER_STATUS_INVALID_VALUE for
     *         a null pointer, or ACLSOLVER_STATUS_INTERNAL_ERROR if the result exceeds INT_MAX.
     */
    aclsolverStatus_t aclsolverGetVersion(int* version);

    /**
     * @brief Create a Jacobi SVD configuration.
     * @param[out] info Host address of a configuration pointer initialized to nullptr.
     * @return ACLSOLVER_STATUS_SUCCESS on success.
     *         ACLSOLVER_STATUS_INVALID_VALUE if info is null, points to device memory or *info is non-null.
     *         ACLSOLVER_STATUS_ALLOC_FAILED if allocation fails.
     */
    aclsolverStatus_t aclsolverDnCreateGesvdjInfo(aclsolverGesvdjInfo_t* info);

    /**
     * @brief Release a Jacobi SVD configuration.
     * @param[in] info Configuration to release. Passing nullptr is a no-op.
     * @return ACLSOLVER_STATUS_SUCCESS on success.
     *         ACLSOLVER_STATUS_INVALID_VALUE if info points to device memory.
     */
    aclsolverStatus_t aclsolverDnDestroyGesvdjInfo(aclsolverGesvdjInfo_t info);

    /**
     * @brief Get the residual from the last single-matrix Jacobi SVD.
     * @param[in] handle Solver handle.
     * @param[in] info Jacobi SVD configuration on the host.
     * @param[out] residual Host output. Returns zero before the first solve.
     * @return ACLSOLVER_STATUS_SUCCESS on success.
     *         ACLSOLVER_STATUS_HANDLE_IS_NULLPTR if handle is null.
     *         ACLSOLVER_STATUS_INVALID_VALUE if info or the output is null, or if handle, info or the output
     *         points to device memory.
     *         ACLSOLVER_STATUS_NOT_SUPPORTED for a batched result.
     */
    aclsolverStatus_t aclsolverDnXgesvdjGetResidual(aclsolverHandle_t handle, aclsolverGesvdjInfo_t info,
                                                    double* residual);

    /**
     * @brief Get the number of sweeps from the last single-matrix Jacobi SVD.
     * @param[in] handle Solver handle.
     * @param[in] info Jacobi SVD configuration on the host.
     * @param[out] executed_sweeps Host output. Returns zero before the first solve.
     * @return ACLSOLVER_STATUS_SUCCESS on success.
     *         ACLSOLVER_STATUS_HANDLE_IS_NULLPTR if handle is null.
     *         ACLSOLVER_STATUS_INVALID_VALUE if info or the output is null, or if handle, info or the output
     *         points to device memory.
     *         ACLSOLVER_STATUS_NOT_SUPPORTED for a batched result.
     */
    aclsolverStatus_t aclsolverDnXgesvdjGetSweeps(aclsolverHandle_t handle, aclsolverGesvdjInfo_t info,
                                                  int* executed_sweeps);

    /**
     * @brief Set the maximum number of Jacobi sweeps.
     * @param[in,out] info Jacobi SVD configuration on the host.
     * @param[in] max_sweeps Value stored without range validation.
     * @return ACLSOLVER_STATUS_SUCCESS on success.
     *         ACLSOLVER_STATUS_INVALID_VALUE if info is null or points to device memory.
     */
    aclsolverStatus_t aclsolverDnXgesvdjSetMaxSweeps(aclsolverGesvdjInfo_t info, int max_sweeps);

    /**
     * @brief Set the sorting flag for batched singular values.
     * @param[in,out] info Jacobi SVD configuration on the host.
     * @param[in] sort_svd Value stored without range validation.
     * @return ACLSOLVER_STATUS_SUCCESS on success.
     *         ACLSOLVER_STATUS_INVALID_VALUE if info is null or points to device memory.
     */
    aclsolverStatus_t aclsolverDnXgesvdjSetSortEig(aclsolverGesvdjInfo_t info, int sort_svd);

    /**
     * @brief Set the Jacobi convergence tolerance.
     * @param[in,out] info Jacobi SVD configuration on the host.
     * @param[in] tolerance Value stored without range validation.
     * @return ACLSOLVER_STATUS_SUCCESS on success.
     *         ACLSOLVER_STATUS_INVALID_VALUE if info is null or points to device memory.
     */
    aclsolverStatus_t aclsolverDnXgesvdjSetTolerance(aclsolverGesvdjInfo_t info, double tolerance);

    /**
     * @brief Create an aclsolver handle
     *
     * Allocates an aclsolver handle on the heap and outputs it via @p handle. The internal
     * structure is opaque to users; the returned void* is used with other APIs.
     *
     * @note A newly created handle has no stream bound. Call aclsolverSetStream with a non-null
     *       stream before calling any solver interface: solver interfaces reject a handle whose
     *       stream is not bound instead of falling back to the default stream.
     *
     * @param handle Output parameter to receive the created handle pointer (void**). *handle
     *               must be nullptr before the call, otherwise it is treated as already existing
     *               to prevent memory leaks.
     * @return ACLSOLVER_STATUS_SUCCESS success
     *         ACLSOLVER_STATUS_HANDLE_IS_NULLPTR handle pointer is null
     *         ACLSOLVER_STATUS_INVALID_VALUE *handle is not null (prevent repeated creation causing memory leak)
     *         ACLSOLVER_STATUS_NOT_INITIALIZED CANN context not initialized
     *         ACLSOLVER_STATUS_ALLOC_FAILED memory allocation failed
     */
    aclsolverStatus_t aclsolverCreate(aclsolverHandle_t* handle);

    /**
     * @brief Destroy an aclsolver handle
     *
     * Releases all resources occupied by the handle created by aclsolverCreate.
     *
     * @param handle The handle to destroy (void*)
     * @return ACLSOLVER_STATUS_SUCCESS success
     *         ACLSOLVER_STATUS_HANDLE_IS_NULLPTR handle is null
     */
    aclsolverStatus_t aclsolverDestroy(aclsolverHandle_t handle);

    /**
     * @brief Set the stream for a handle
     * @param handle aclsolver handle (void*)
     * @param stream The stream to bind; must be non-null, nullptr is rejected and never means the default stream
     * @return ACLSOLVER_STATUS_SUCCESS success
     *         ACLSOLVER_STATUS_HANDLE_IS_NULLPTR handle is null
     *         ACLSOLVER_STATUS_INVALID_VALUE stream is null
     */
    aclsolverStatus_t aclsolverSetStream(aclsolverHandle_t handle, aclrtStream stream);

    /**
     * @brief Get the stream of a handle
     * @param handle aclsolver handle (void*)
     * @param stream Output parameter, returns the current stream
     * @return ACLSOLVER_STATUS_SUCCESS success
     *         ACLSOLVER_STATUS_HANDLE_IS_NULLPTR handle is null
     *         ACLSOLVER_STATUS_INVALID_VALUE stream output parameter is null
     */
    aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t handle, aclrtStream* stream);

    /**
     * @brief Set the deterministic mode of a solver handle
     *
     * Selects whether solver routines called with @p handle compute bitwise deterministic
     * results for repeated executions with the same inputs. A newly created handle uses
     * ACLSOLVER_DETERMINISTIC_RESULTS. The mode is stored per handle and can be queried
     * with aclsolverDnGetDeterministicMode.
     *
     * @param handle aclsolver handle (void*)
     * @param mode ACLSOLVER_DETERMINISTIC_RESULTS (1) or
     *             ACLSOLVER_ALLOW_NON_DETERMINISTIC_RESULTS (2)
     * @return ACLSOLVER_STATUS_SUCCESS success
     *         ACLSOLVER_STATUS_HANDLE_IS_NULLPTR handle is null
     *         ACLSOLVER_STATUS_INVALID_VALUE mode is not a supported deterministic mode;
     *         the previously stored mode is unchanged
     */
    aclsolverStatus_t aclsolverDnSetDeterministicMode(aclsolverHandle_t handle, aclsolverDeterministicMode_t mode);

    /**
     * @brief Get the deterministic mode of a solver handle
     *
     * Returns the mode stored by aclsolverDnSetDeterministicMode, or
     * ACLSOLVER_DETERMINISTIC_RESULTS for a handle that has never been configured.
     *
     * @param handle aclsolver handle (void*)
     * @param mode Host output for the current deterministic mode
     * @return ACLSOLVER_STATUS_SUCCESS success
     *         ACLSOLVER_STATUS_HANDLE_IS_NULLPTR handle is null
     *         ACLSOLVER_STATUS_INVALID_VALUE mode is null or points to Device memory;
     *         the output is unchanged
     */
    aclsolverStatus_t aclsolverDnGetDeterministicMode(aclsolverHandle_t handle, aclsolverDeterministicMode_t* mode);

    /**
     * @brief Query a library-level version property of ops-solver
     *
     * Returns a single numeric version component (major, minor, or patch level) of the
     * ops-solver library via @p value. Call multiple times with different @p type values
     * to obtain the full major.minor.patch version. This query does not require an
     * aclsolver handle, stream, or initialized CANN context. This API is supported
     * only on Ascend 950PR and Ascend 950DT.
     *
     * @param type  Library property to query:
     *              ACLSOLVER_MAJOR_VERSION (0), ACLSOLVER_MINOR_VERSION (1), or
     *              ACLSOLVER_PATCH_LEVEL (2).
     * @param value Caller-provided writable Host pointer. Memory location is not checked.
     *              Unmodified on failure.
     * @return ACLSOLVER_STATUS_SUCCESS on success;
     *         ACLSOLVER_STATUS_INVALID_VALUE if @p value is null or @p type is unsupported.
     */
    aclsolverStatus_t aclsolverGetProperty(aclsolverLibraryPropertyType_t type, int* value);

    /**
     * @brief Create a parameter object for the generic (X-prefixed) interfaces
     *
     * The object is created with default values: every routine selects ACLSOLVER_ALG_0. It is host
     * memory, opaque to users, and released by aclsolverDnDestroyParams. The previous content of
     * @p *params is overwritten.
     *
     * @param params Output parameter to receive the created object (void**)
     * @return ACLSOLVER_STATUS_SUCCESS success
     *         ACLSOLVER_STATUS_INVALID_VALUE params is null or points to Device memory
     *         ACLSOLVER_STATUS_ALLOC_FAILED memory allocation failed
     */
    aclsolverStatus_t aclsolverDnCreateParams(aclsolverParams_t* params);

    /**
     * @brief Destroy a parameter object created by aclsolverDnCreateParams
     *
     * Only objects returned by aclsolverDnCreateParams are destroyed. Any other pointer, including
     * an object that was already destroyed, is rejected without being accessed.
     *
     * @param params The parameter object to destroy (void*)
     * @return ACLSOLVER_STATUS_SUCCESS success
     *         ACLSOLVER_STATUS_INVALID_VALUE params is null or is not a live object created by
     *         aclsolverDnCreateParams
     */
    aclsolverStatus_t aclsolverDnDestroyParams(aclsolverParams_t params);

    /**
     * @brief Select the algorithm of one routine in a parameter object
     *
     * The selection is stored in @p params and takes effect when a generic interface that reads the
     * parameter object is called with it. The accepted routine and algorithm combinations are:
     * - ACLSOLVER_FUNC_GETRF, ACLSOLVER_FUNC_SYEVBATCHED, ACLSOLVER_FUNC_GESVD and
     *   ACLSOLVER_FUNC_GEEV: ACLSOLVER_ALG_0 or ACLSOLVER_ALG_1
     * - ACLSOLVER_FUNC_SYEVD: ACLSOLVER_ALG_0, ACLSOLVER_ALG_1 or ACLSOLVER_ALG_2
     * - ACLSOLVER_FUNC_POTRF and ACLSOLVER_FUNC_GEQRF: ACLSOLVER_ALG_0
     * Any other combination is a wrong combination. nullptr in place of the object is not accepted
     * here because there is nothing to configure.
     *
     * @param params Parameter object created by aclsolverDnCreateParams (void*)
     * @param function The routine to be configured
     * @param algo The algorithm to select
     * @return ACLSOLVER_STATUS_SUCCESS success
     *         ACLSOLVER_STATUS_INVALID_VALUE params is null or is not a live object created by
     *         aclsolverDnCreateParams, or function and algo form a wrong combination
     */
    aclsolverStatus_t aclsolverDnSetAdvOptions(aclsolverParams_t params, aclsolverFunction_t function,
                                               aclsolverAlgMode_t algo);

    /**
     * @brief Query Device and Host workspace sizes in bytes for aclsolverDnXhetrf on Ascend 950.
     * A and ipiv are not dereferenced. Pass the same pivoting choice (null or non-null ipiv)
     * to both calls. The output sizes must be separate writable Host variables.
     * The data type and compute type must match (complex FP32 or FP64).
     */
    aclsolverStatus_t aclsolverDnXhetrf_bufferSize(aclsolverHandle_t handle, aclsolverParams_t params,
                                                   aclsolverFillMode_t uplo, int64_t n, aclsolverDataType_t dataTypeA,
                                                   const void* A, int64_t lda, const int64_t* ipiv,
                                                   aclsolverDataType_t computeType, size_t* workspaceInBytesOnDevice,
                                                   size_t* workspaceInBytesOnHost);

    /**
     * @brief Factor a column-major Hermitian matrix in place using Bunch-Kaufman diagonal pivoting.
     * Only the selected triangle of Device A is accessed. The diagonal is real. Its input imaginary part is ignored.
     * params may be null or a live aclsolverDnCreateParams object. lda must be at least max(1,n).
     * Device ipiv holds n one-based pivots. Equal negative pairs mark 2x2 blocks. Null disables pivoting.
     * Device info receives zero on success or the first one-based singular pivot index.
     * Bind a non-null stream before execution. Device buffers must be disjoint and naturally aligned.
     * FP32 runs on the handle stream. FP64 synchronizes it and uses caller-provided, 8-byte aligned
     * Host workspace for double-precision arithmetic. Neither path requires Device workspace.
     */
    aclsolverStatus_t aclsolverDnXhetrf(aclsolverHandle_t handle, aclsolverParams_t params, aclsolverFillMode_t uplo,
                                        int64_t n, aclsolverDataType_t dataTypeA, void* A, int64_t lda, int64_t* ipiv,
                                        aclsolverDataType_t computeType, void* bufferOnDevice,
                                        size_t workspaceInBytesOnDevice, void* bufferOnHost,
                                        size_t workspaceInBytesOnHost, int* info);

    /**
     * @brief Query Device and Host workspace sizes in bytes for aclsolverDnXsytrf on Ascend 950.
     * A and ipiv are not dereferenced. Pass the same pivoting choice (null or non-null ipiv)
     * to both calls. The output sizes must be separate writable Host variables.
     * The data type and compute type must match (real or complex FP32 or FP64).
     */
    aclsolverStatus_t aclsolverDnXsytrf_bufferSize(aclsolverHandle_t handle, aclsolverParams_t params,
                                                   aclsolverFillMode_t uplo, int64_t n, aclsolverDataType_t dataTypeA,
                                                   const void* A, int64_t lda, const int64_t* ipiv,
                                                   aclsolverDataType_t computeType, size_t* workspaceInBytesOnDevice,
                                                   size_t* workspaceInBytesOnHost);

    /**
     * @brief Factor a column-major symmetric matrix in place using Bunch-Kaufman diagonal pivoting.
     * Only the selected triangle of Device A is accessed. Complex matrices use transpose without conjugation.
     * params may be null or a live aclsolverDnCreateParams object. lda must be at least max(1,n).
     * Device ipiv holds n one-based pivots. Equal negative pairs mark 2x2 blocks. Null disables pivoting.
     * Device info receives zero on success or the first one-based singular pivot index.
     * Bind a non-null stream before execution. Device buffers must be disjoint and naturally aligned.
     * FP32 runs on the handle stream. FP64 synchronizes it and uses caller-provided, 8-byte aligned
     * Host workspace for double-precision arithmetic. Neither path requires Device workspace.
     */
    aclsolverStatus_t aclsolverDnXsytrf(aclsolverHandle_t handle, aclsolverParams_t params, aclsolverFillMode_t uplo,
                                        int64_t n, aclsolverDataType_t dataTypeA, void* A, int64_t lda, int64_t* ipiv,
                                        aclsolverDataType_t computeType, void* bufferOnDevice,
                                        size_t workspaceInBytesOnDevice, void* bufferOnHost,
                                        size_t workspaceInBytesOnHost, int* info);

    /**
     * @brief Query Device and Host workspace sizes in bytes for aclsolverDnXsytrs on Ascend 950PR/950DT.
     * A and B may be null. Use the same pivoting mode in both calls. Supply two distinct Host outputs.
     * A and B must use the same type (real or complex FP32 or FP64).
     */
    aclsolverStatus_t aclsolverDnXsytrs_bufferSize(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int64_t n,
                                                   int64_t nrhs, aclsolverDataType_t dataTypeA, const void* A,
                                                   int64_t lda, const int64_t* devIpiv, aclsolverDataType_t dataTypeB,
                                                   void* B, int64_t ldb, size_t* workspaceInBytesOnDevice,
                                                   size_t* workspaceInBytesOnHost);

    /**
     * @brief Solve a symmetric indefinite system with read-only Xsytrf factors.
     * Overwrite the n by nrhs Device matrix B. Both matrices are column-major with lda, ldb >= max(1,n).
     * devIpiv holds n one-based Device indices, or null for unpivoted factors. Complex factors use the ordinary
     * transpose. Bind a non-null stream. FP32 runs asynchronously. FP64 synchronizes before using 8-byte aligned Host
     * workspace. devInfo is a Device integer receiving zero on success or a negative argument index excluding handle.
     * Supply nonsingular factors and disjoint, naturally aligned buffers.
     */
    aclsolverStatus_t aclsolverDnXsytrs(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int64_t n, int64_t nrhs,
                                        aclsolverDataType_t dataTypeA, const void* A, int64_t lda,
                                        const int64_t* devIpiv, aclsolverDataType_t dataTypeB, void* B, int64_t ldb,
                                        void* bufferOnDevice, size_t workspaceInBytesOnDevice, void* bufferOnHost,
                                        size_t workspaceInBytesOnHost, int* devInfo);

    /**
     * @brief Set the logging callback function
     *
     * Once set, log messages are delivered to @p callback instead of the log file. Passing nullptr
     * removes the callback and restores file or standard output logging.
     *
     * @note The callback runs on the thread that logs. If it throws, the exception is discarded and the
     *       message is written to the file instead. Messages logged from inside the callback are
     *       written to the file instead of invoking the callback again. A call that has already
     *       started in another thread may still run the previous callback after this function
     *       returns, so the callback code must stay valid until such calls have finished. The
     *       @p message pointer is valid only during the call. Messages that the library logs while it
     *       is releasing resources of a handle are written to the file instead of invoking the
     *       callback, because the callback must not call aclsolver APIs on that handle.
     *
     * @param callback The callback function, or nullptr to remove it
     * @return ACLSOLVER_STATUS_SUCCESS success
     */
    aclsolverStatus_t aclsolverDnLoggerSetCallback(aclsolverLoggerCallback_t callback);

    /**
     * @brief Set the logging output file
     *
     * @note The caller owns @p file and must keep it open for write until logging is redirected or
     *       the process ends; aclsolver never closes it. It must be an ordinary file stream such as
     *       the result of fopen, not a stream with user-defined write functions. The path or stream
     *       must not come from an untrusted source in a privileged process.
     *
     * @note The call waits until messages still being written to the previous output have finished,
     *       so the caller may close the previous stream once it returns. The caller must not hold the
     *       lock of the current logging output stream (for example after flockfile on standard output)
     *       while calling it: messages that other threads are writing to that stream cannot finish and
     *       the call does not return.
     *
     * @param file An open file with write permission; nullptr is rejected
     * @return ACLSOLVER_STATUS_SUCCESS success
     *         ACLSOLVER_STATUS_INVALID_VALUE file is null
     */
    aclsolverStatus_t aclsolverDnLoggerSetFile(FILE* file);

    /**
     * @brief Open a logging output file
     *
     * The file is created or truncated at @p logFile and owned by aclsolver: it is closed when
     * logging is redirected by this function or aclsolverDnLoggerSetFile, and by
     * aclsolverDnLoggerForceDisable. The target must be a regular file: symbolic links are not
     * followed and other file types, such as a FIFO, are rejected. When logging has been forcibly
     * disabled, a non-empty path returns success immediately without waiting for messages and
     * without creating or truncating the file; null and empty paths are still rejected. @p logFile
     * must not come from an untrusted source in a privileged process.
     *
     * @note The call waits until messages still being written to the previous output have finished, so
     *       the caller may close the previous stream once it returns. The caller must not hold the lock
     *       of the current logging output stream (for example after flockfile on standard output) while
     *       calling it: messages that other threads are writing to that stream cannot finish and the
     *       call does not return. When logging has been forcibly disabled, the call returns after the
     *       checks above without waiting for messages.
     *
     * @param logFile Path of the logging output file; nullptr and an empty string are rejected
     * @return ACLSOLVER_STATUS_SUCCESS success (for a non-empty path also when logging is forcibly disabled)
     *         ACLSOLVER_STATUS_INVALID_VALUE logFile is null or empty
     *         ACLSOLVER_STATUS_INTERNAL_ERROR the file cannot be opened or is not a regular file
     */
    aclsolverStatus_t aclsolverDnLoggerOpenFile(const char* logFile);

    /**
     * @brief Set the maximum logging level
     *
     * Messages above @p level are discarded. A message is emitted only when its level is at most
     * @p level and its bit is present in the logging mask.
     *
     * Logging is off by default. It can also be enabled before the process starts through the
     * environment variables ACLSOLVERDN_LOG_LEVEL (0 to 5), ACLSOLVERDN_LOG_MASK (bitwise or of
     * aclsolverLogMask_t values) and ACLSOLVERDN_LOG_FILE (output path; the first "%i" is replaced
     * with the process id). An invalid level or mask leaves logging off. When a file is named but
     * cannot be opened, standard output is used. The file is created readable and writable by the
     * current user only; an existing regular file owned by the current user is appended to, while
     * symbolic links and other non-regular files are rejected. Calls of the logging API override the
     * environment. In a privileged process the environment is not read.
     *
     * @param level One of aclsolverLogLevel_t
     * @return ACLSOLVER_STATUS_SUCCESS success
     *         ACLSOLVER_STATUS_INVALID_VALUE level is outside [0, 5]
     */
    aclsolverStatus_t aclsolverDnLoggerSetLevel(int level);

    /**
     * @brief Set the logging mask
     *
     * @param mask Bitwise or of aclsolverLogMask_t values
     * @return ACLSOLVER_STATUS_SUCCESS success
     */
    aclsolverStatus_t aclsolverDnLoggerSetMask(int mask);

    /**
     * @brief Disable logging for the entire run
     *
     * No new message is logged through the logging API after this call, and later logging settings
     * cannot re-enable it. The callback is cleared and the file opened by
     * aclsolverDnLoggerOpenFile or the environment is closed. A logging call that has already
     * started in another thread may still invoke the old callback after this call returns.
     * Messages being written to the file opened by aclsolverDnLoggerOpenFile or the environment, or
     * to the stream set by aclsolverDnLoggerSetFile, finish before this call returns. Messages
     * written to standard output are not waited for, unless that stream was set by
     * aclsolverDnLoggerSetFile. The caller must not hold the lock of the file or stream that is
     * waited for (for example after flockfile on such a stream) while calling it: messages that
     * other threads are writing to it cannot finish and the call does not return.
     *
     * @return ACLSOLVER_STATUS_SUCCESS success
     */
    aclsolverStatus_t aclsolverDnLoggerForceDisable(void);

    /**
     * @brief Create Jacobi eigensolver parameters in a Host output slot initialized to NULL.
     * Defaults are machine accuracy, 100 sweeps and ascending eigenvalue order.
     * Returns ALLOC_FAILED on allocation failure. Serialize all uses of the same object.
     */
    aclsolverStatus_t aclsolverDnCreateSyevjInfo(aclsolverSyevjInfo_t* info);

    /** Release the object created by aclsolverDnCreateSyevjInfo. */
    aclsolverStatus_t aclsolverDnDestroySyevjInfo(aclsolverSyevjInfo_t info);

    /** Set the relative Jacobi convergence tolerance. Zero selects machine accuracy. */
    aclsolverStatus_t aclsolverDnXsyevjSetTolerance(aclsolverSyevjInfo_t info, double tolerance);

    /** Set a strictly positive upper bound on the number of Jacobi sweeps. */
    aclsolverStatus_t aclsolverDnXsyevjSetMaxSweeps(aclsolverSyevjInfo_t info, int maxSweeps);

    /** Zero disables sorting for SsyevjBatched and CheevjBatched. Single-matrix solves always sort ascending. */
    aclsolverStatus_t aclsolverDnXsyevjSetSortEig(aclsolverSyevjInfo_t info, int sortEig);

    /**
     * Query the last single-matrix Jacobi result on the Host. Both queries return NOT_SUPPORTED
     * after a batched solve and INTERNAL_ERROR before a result is available. Errors leave outputs unchanged.
     * The residual is the Frobenius norm of the off-diagonal part after the last sweep.
     */
    aclsolverStatus_t aclsolverDnXsyevjGetResidual(aclsolverHandle_t handle, aclsolverSyevjInfo_t info,
                                                   double* residual);
    aclsolverStatus_t aclsolverDnXsyevjGetSweeps(aclsolverHandle_t handle, aclsolverSyevjInfo_t info,
                                                 int* executedSweeps);

    /**
     * FLOAT32 dense real solver C APIs. Matrix, workspace, pivot and info buffers
     * are Device memory. Matrices use column-major storage with caller-provided
     * leading dimensions. Lwork is a Host output, measured in float elements;
     * query A may be null. Null pivots select factorization/solve without pivoting.
     * getrf returns packed LU and 1-based row pivots. getri consumes those factors
     * and pivots, then overwrites A with its inverse. Batched APIs use Device arrays
     * of Device pointers and independent output matrices. getrf enforces m<=8192,
     * getri and getriBatched enforce n<=4096, and matinv accepts n<=32; shapes
     * beyond these limits return INVALID_VALUE in both entries (the queries
     * write no status buffer; the execute entries additionally write devInfo=-1).
     * info is 0 on success, -i for an illegal argument excluding handle, or the
     * first positive zero U diagonal. Errors in an unusable info buffer cannot
     * be written to that buffer. Device metadata/value checks require caller-stream
     * synchronization to return INVALID_VALUE; matrix arithmetic stays on AI Core.
     * The solve stage below is the exception: aclsolverSgetrs/Cgetrs take Host
     * buffers and stage them internally, see their own contract comments.
     */
    aclsolverStatus_t aclsolverSgetrf_bufferSize(aclsolverHandle_t handle, int m, int n, float* A, int lda, int* Lwork);
    aclsolverStatus_t aclsolverSgetrf(aclsolverHandle_t handle, int m, int n, float* A, int lda, float* Workspace,
                                      int* devIpiv, int* devInfo);
    aclsolverStatus_t aclsolverSgetri_bufferSize(aclsolverHandle_t handle, int n, float* A, int lda, int* Lwork);
    aclsolverStatus_t aclsolverSgetri(aclsolverHandle_t handle, int n, float* A, int lda, int* devIpiv,
                                      float* Workspace, int Lwork, int* devInfo);
    /**
     * Out-of-place inverse from LU. Aarray and Carray are Device arrays of Device pointers;
     * PivotArray contains n * batchSize pivots, or is null for no pivoting. For n == 0 and
     * batchSize > 0, Aarray, PivotArray and Carray may be null and are not accessed;
     * infoArray must still provide batchSize Device integers and is cleared to zero.
     * lda and ldc must remain at least 1.
     */
    aclsolverStatus_t aclsolverSgetriBatched(aclsolverHandle_t handle, int n, const float* const Aarray[], int lda,
                                             const int* PivotArray, float* const Carray[], int ldc, int* infoArray,
                                             int batchSize);
    aclsolverStatus_t aclsolverSmatinvBatched(aclsolverHandle_t handle, int n, const float* const A[], int lda,
                                              float* const Ainv[], int lda_inv, int* info, int batchSize);

    /**
     * @brief Query Device and Host workspace sizes in bytes for aclsolverDnXhetrs on Ascend 950PR/950DT.
     * A and B may be null. Use the same pivoting mode in both calls. Supply two distinct Host outputs.
     * A and B must use the same type (complex FP32 or FP64).
     */
    aclsolverStatus_t aclsolverDnXhetrs_bufferSize(aclsolverHandle_t handle, aclsolverParams_t params,
                                                   aclsolverFillMode_t uplo, int64_t n, int64_t nrhs,
                                                   aclsolverDataType_t dataTypeA, const void* A, int64_t lda,
                                                   const int64_t* ipiv, aclsolverDataType_t dataTypeB, void* B,
                                                   int64_t ldb, size_t* workspaceInBytesOnDevice,
                                                   size_t* workspaceInBytesOnHost);

    /**
     * @brief Solve a Hermitian indefinite system with read-only Xhetrf factors.
     * Overwrite the n by nrhs Device matrix B. Both matrices are column-major with lda, ldb >= max(1,n).
     * ipiv holds n one-based Device indices, or null for unpivoted factors. params is null or a live object from
     * aclsolverDnCreateParams. Bind a non-null stream. FP32 runs asynchronously. FP64 synchronizes before using 8-byte
     * aligned Host workspace. info is a Device integer receiving zero on success or a negative argument index excluding
     * handle. Supply nonsingular factors and disjoint, naturally aligned buffers.
     */
    aclsolverStatus_t aclsolverDnXhetrs(aclsolverHandle_t handle, aclsolverParams_t params, aclsolverFillMode_t uplo,
                                        int64_t n, int64_t nrhs, aclsolverDataType_t dataTypeA, const void* A,
                                        int64_t lda, const int64_t* ipiv, aclsolverDataType_t dataTypeB, void* B,
                                        int64_t ldb, void* bufferOnDevice, size_t workspaceInBytesOnDevice,
                                        void* bufferOnHost, size_t workspaceInBytesOnHost, int* info);

    /**
     * @brief Query the workspace for a complex Hermitian Cholesky factorization.
     *
     * No device work is launched. Workspace counts are complex elements, not bytes.
     * All Cholesky matrices are column major; unselected triangles are not read.
     * Compute calls and info writes are asynchronous on the non-null stream bound via
     * aclsolverSetStream (unbound/default streams are rejected with INVALID_VALUE). Check
     * the host return status before interpreting info:
     * SUCCESS and completed stream: info=0 or a documented positive numerical result;
     * INVALID_VALUE with valid handle/stream/info: a negative argument index excluding
     * handle. For allocation, initialization or execution failures, info is undefined.
     * Valid dimension bounds do not guarantee that inputs and scratch fit available HBM.
     * Cholesky handles are not safe for concurrent host-thread use. The caller must
     * serialize queries, SetStream, compute and Destroy on the same handle; Destroy
     * must not overlap any other thread using that handle. Different handles are independent.
     *
     * @param handle Initialized solver handle; calls on one handle must be serialized.
     * @param uplo LOWER or UPPER triangle.
     * @param n Matrix order, 0 <= n <= 4096.
     * @param A Device matrix. The query does not access A and accepts nullptr.
     * @param lda Column stride in complex elements, at least max(1,n).
     * @param Lwork Host output count; zero is valid and permits a null workspace.
     * @return SUCCESS, INVALID_VALUE for invalid arguments, or NOT_INITIALIZED for a null handle.
     */
    aclsolverStatus_t aclsolverCpotrf_bufferSize(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int n,
                                                 aclsolverFloatComplex* A, int lda, int* Lwork);

    /**
     * @brief Factor a complex Hermitian positive definite matrix into L or U in place.
     * @param handle Initialized, caller-serialized handle; see aclsolverCpotrf_bufferSize for info validity.
     * @param uplo LOWER computes A=L*L^H; UPPER computes A=U^H*U.
     * @param n Matrix order, 0 <= n <= 4096; n=0 succeeds without matrix access.
     * @param A Device matrix; selected triangle is overwritten, lda padding is preserved.
     * @param lda Column stride in complex elements, at least max(1,n).
     * @param Workspace Device workspace; may be null when the queried count is zero.
     * @param Lwork Available workspace count in complex elements, at least the queried count.
     * @param devInfo Device scalar: zero on success; positive first non-positive pivot (one based);
     *                negative invalid argument index (excluding handle). Earlier columns are completed.
     * @note The effective Device ranges of A, Workspace (Lwork elements), and devInfo must be disjoint.
     *       Keep these buffers valid until the handle stream completes.
     * @return SUCCESS (including numerical failure reported in devInfo), INVALID_VALUE,
     *         NOT_INITIALIZED, or a handle/stream error. See the shared info validity contract.
     */
    aclsolverStatus_t aclsolverCpotrf(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int n,
                                      aclsolverFloatComplex* A, int lda, aclsolverFloatComplex* Workspace, int Lwork,
                                      int* devInfo);

    /**
     * @brief Solve the system represented by an existing complex Cholesky factor; overwrite B with X.
     * @param handle Initialized, caller-serialized handle; see aclsolverCpotrf_bufferSize for info validity.
     * @param uplo Select the stored LOWER factor L or UPPER factor U; match the preceding factorization.
     * @param n Matrix order, 0 <= n <= 4096.
     * @param nrhs Right-hand side count, 0 <= nrhs <= 128. n=0 or nrhs=0 is empty.
     * @param A Read-only device factor; may be null for an empty problem. Positive definiteness
     *          must be checked by the preceding factorization, not by this solve.
     * @param lda Factor column stride in complex elements, at least max(1,n).
     * @param B Device column-major n-by-nrhs matrix, overwritten by X; may be null for an empty problem.
     * @param ldb B column stride in complex elements, at least max(1,n); padding is preserved.
     * @param devInfo Device scalar, zero or negative invalid argument index excluding handle.
     * @return SUCCESS, INVALID_VALUE, NOT_INITIALIZED, ALLOC_FAILED, or a handle/stream error.
     *         Internal scratch is retained until handle destruction; its streams must outlive the handle.
     */
    aclsolverStatus_t aclsolverCpotrs(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int n, int nrhs,
                                      const aclsolverFloatComplex* A, int lda, aclsolverFloatComplex* B, int ldb,
                                      int* devInfo);

    /**
     * @brief Query workspace for the inverse from a complex Cholesky factor, without device work.
     * @param handle Initialized, caller-serialized solver handle.
     * @param uplo Select the stored LOWER or UPPER factor.
     * @param n Matrix order, 0 <= n <= 4096.
     * @param A Device factor. The query does not access A and accepts nullptr.
     * @param lda Column stride in complex elements, at least max(1,n).
     * @param Lwork Host output count in complex elements; zero permits a null workspace.
     * @return SUCCESS, INVALID_VALUE, or NOT_INITIALIZED. See aclsolverCpotrf_bufferSize for shared contracts.
     */
    aclsolverStatus_t aclsolverCpotri_bufferSize(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int n,
                                                 aclsolverFloatComplex* A, int lda, int* Lwork);

    /**
     * @brief Form the selected triangle of the inverse from a complex Cholesky factor in place.
     * @param handle Initialized, caller-serialized handle; see aclsolverCpotrf_bufferSize for info validity.
     * @param uplo Select the stored LOWER or UPPER factor and the inverse triangle to produce.
     * @param n Matrix order, 0 <= n <= 4096; n=0 succeeds without matrix access.
     * @param A Device factor; selected triangle is overwritten, lda padding is preserved.
     * @param lda Column stride in complex elements, at least max(1,n).
     * @param Workspace Device workspace; may be null when the queried count is zero.
     * @param Lwork Available workspace count in complex elements, at least the queried count.
     * @param devInfo Device scalar: zero, positive one-based index of the first invalid diagonal
     *                (non-positive real part, non-zero imaginary part, or non-finite value), or
     *                negative invalid argument index excluding handle.
     * @return SUCCESS (including numerical failure in devInfo), INVALID_VALUE, NOT_INITIALIZED,
     *         or a handle/stream error. See the shared info validity contract.
     */
    aclsolverStatus_t aclsolverCpotri(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int n,
                                      aclsolverFloatComplex* A, int lda, aclsolverFloatComplex* Workspace, int Lwork,
                                      int* devInfo);

    /**
     * @brief Factor a batch of independent complex Hermitian matrices in place.
     * @param handle Initialized, caller-serialized handle; see aclsolverCpotrf_bufferSize for info validity.
     * @param uplo LOWER or UPPER triangle for every matrix.
     * @param n Matrix order, 0 <= n <= 4096.
     * @param Aarray Device array of device matrix pointers; matrices may be disjoint. May be null
     *               when n=0 or batchSize=0; selected triangles are overwritten.
     * @param lda Column stride in complex elements, at least max(1,n); padding is preserved.
     * @param infoArray Device array of max(1,batchSize) integers: one result per matrix;
     *                  positive first non-positive pivot (one based). Argument errors use infoArray[0].
     *                  Numerical results require SUCCESS and stream completion; allocation,
     *                  initialization or execution failure leaves info undefined, even if zero.
     * @param batchSize Batch count, 0 <= batchSize <= 1000000. Empty batches still require writable info.
     * @return SUCCESS, INVALID_VALUE, NOT_INITIALIZED, ALLOC_FAILED, or a handle/stream error.
     *         Inputs and internal workspace must fit available HBM; dimension limits are independent.
     *         Large n and batchSize maxima cannot generally be combined; see docs/zh/cholesky.md.
     */
    aclsolverStatus_t aclsolverCpotrfBatched(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int n,
                                             aclsolverFloatComplex* Aarray[], int lda, int* infoArray, int batchSize);

    /**
     * @brief Solve a batch using read-only complex Cholesky factors; overwrite each B with X.
     * @param handle Initialized, caller-serialized handle; see aclsolverCpotrf_bufferSize for info validity.
     * @param uplo Select LOWER or UPPER factors for the whole batch.
     * @param n Matrix order, 0 <= n <= 4096.
     * @param nrhs Must be 1 for n>0 and batchSize>0; empty problems accept 0 <= nrhs <= 128.
     * @param Aarray Read-only device pointer table of read-only factors, including disjoint matrices.
     *               May be null for n=0 or batchSize=0; factors must already be valid. For a non-empty
     *               problem every table slot must point to a valid factor.
     * @param lda Factor column stride in complex elements, at least max(1,n).
     * @param Barray Device pointer table of writable n-by-1 matrices; the table is not modified.
     *               May be null for n=0 or batchSize=0. For a non-empty problem every table slot must
     *               point to a valid writable RHS buffer.
     * @param ldb B column stride in complex elements, at least max(1,n); padding is preserved.
     * @param info Non-null writable Device int array of at least max(1, batchSize) elements, required
     *             even when n=0 or batchSize=0. info[0] is set to zero for an empty successful call; an
     *             invalid argument is reported as a negative one-based parameter index (excluding handle)
     *             in info[0]. The order is
     *             uplo,n,nrhs,Aarray,lda,Barray,ldb,info,batchSize, so invalid nrhs/n/lda/ldb/batchSize
     *             report -3/-2/-5/-7/-9 respectively.
     * @param batchSize Batch count, 0 <= batchSize <= 1000000; zero performs no matrix access. A negative
     *                  or over-limit value returns INVALID_VALUE and reports -9 when info is writable.
     * @return SUCCESS, INVALID_VALUE, NOT_INITIALIZED, ALLOC_FAILED, or a handle/stream error.
     *         Inputs and scratch must fit available HBM. Scratch streams must outlive the handle.
     */
    aclsolverStatus_t aclsolverCpotrsBatched(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int n, int nrhs,
                                             const aclsolverFloatComplex* const Aarray[], int lda,
                                             aclsolverFloatComplex* Barray[], int ldb, int* info, int batchSize);

    /**
     * @brief Query complex QR workspace without reading device data or launching kernels.
     * @param handle Non-null solver handle. QR APIs use column-major device matrices.
     * @param m Non-negative row count.
     * @param n Non-negative column count.
     * @param A Device matrix; may be null for an empty problem.
     * @param lda Column stride, at least max(1,m).
     * @param Lwork Host output workspace count in complex elements, not bytes.
     * @return SUCCESS, INVALID_VALUE, or HANDLE_IS_NULLPTR. On non-950 builds a non-null
     *         handle returns ARCH_MISMATCH without accessing inputs or outputs.
     */
    aclsolverStatus_t aclsolverCgeqrf_bufferSize(aclsolverHandle_t handle, int m, int n, aclsolverFloatComplex* A,
                                                 int lda, int* Lwork);
    /**
     * @brief Factor A=Q*R in place, retaining Householder vectors below the diagonal.
     * @param handle Solver handle; input validation synchronizes its stream and reads back
     *               a four-byte status. Main computation and info writes use the same stream.
     * @param m Non-negative row count.
     * @param n Non-negative column count.
     * @param A Device input/output matrix; padding is preserved. Null is allowed if empty.
     * @param lda Column stride, at least max(1,m).
     * @param TAU Device output coefficients, min(m,n) complex elements; may be null if empty.
     * @param Workspace Device scratch allocated according to the matching bufferSize query;
     *                  may be null when that query returns zero.
     * @param Lwork Available scratch size in complex elements.
     * @param devInfo Writable device integer: zero on success or negative argument index
     *                excluding handle, when valid storage is available for error reporting.
     * @return SUCCESS, INVALID_VALUE, HANDLE_IS_NULLPTR, or a handle/stream error.
     *         Non-950 calls with a non-null handle return ARCH_MISMATCH without memory access.
     */
    aclsolverStatus_t aclsolverCgeqrf(aclsolverHandle_t handle, int m, int n, aclsolverFloatComplex* A, int lda,
                                      aclsolverFloatComplex* TAU, aclsolverFloatComplex* Workspace, int Lwork,
                                      int* devInfo);
    /**
     * @brief Query workspace for explicitly forming Q; no device data is read.
     * @param handle Non-null solver handle.
     * @param m Row count, m >= n.
     * @param n Column count, n >= k.
     * @param k Non-negative number of reflectors.
     * @param A Device column-major packed reflectors; may be null for an empty problem.
     * @param lda Column stride, at least max(1,m).
     * @param tau Device reflector coefficients; may be null when k=0.
     * @param lwork Host output count in complex elements.
     * @return SUCCESS, INVALID_VALUE, HANDLE_IS_NULLPTR, or ARCH_MISMATCH on non-950 builds.
     */
    aclsolverStatus_t aclsolverCungqr_bufferSize(aclsolverHandle_t handle, int m, int n, int k,
                                                 const aclsolverFloatComplex* A, int lda,
                                                 const aclsolverFloatComplex* tau, int* lwork);
    /**
     * @brief Form m-by-n Q in place from k Householder reflectors.
     * @param handle Solver handle; synchronization follows aclsolverCgeqrf.
     * @param m Row count, m >= n.
     * @param n Column count, n >= k.
     * @param k Non-negative reflector count; k=0 produces identity columns.
     * @param A Device packed reflectors, overwritten with Q; padding is preserved.
     * @param lda Column stride, at least max(1,m).
     * @param tau Read-only device coefficients; may be null when k=0.
     * @param work Device scratch from the matching query; must not overlap input/output,
     *             and may be null when the query returns zero.
     * @param lwork Scratch size in complex elements.
     * @param devInfo Writable device status, zero or negative argument index excluding handle.
     * @return SUCCESS, INVALID_VALUE, HANDLE_IS_NULLPTR, a handle/stream error, or
     *         ARCH_MISMATCH for a non-null handle on non-950 builds.
     */
    aclsolverStatus_t aclsolverCungqr(aclsolverHandle_t handle, int m, int n, int k, aclsolverFloatComplex* A, int lda,
                                      const aclsolverFloatComplex* tau, aclsolverFloatComplex* work, int lwork,
                                      int* devInfo);

    /**
     * @brief Query the Device workspace for aclsolverDnCungtr on Ascend 950PR and 950DT.
     * A and tau may be null. On success the Host output lwork contains max(0, n - 1)
     * aclsolverFloatComplex elements. The query requires no stream and leaves lwork unchanged on error.
     */
    aclsolverStatus_t aclsolverDnCungtr_bufferSize(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int n,
                                                   const aclsolverFloatComplex* A, int lda,
                                                   const aclsolverFloatComplex* tau, int* lwork);

    /**
     * @brief Form the unitary matrix Q in place from Chetrd reflectors.
     * A holds lda * n column-major Device elements, with n >= 0 and lda >= max(1, n).
     * LOWER uses H(1)...H(n-1) and UPPER uses H(n-1)...H(1). Padding and tau are preserved.
     * For n > 1, pass n - 1 Device scalars in tau and at least n - 1 elements in work.
     * A successful call enqueues work on the bound stream. Device devInfo receives 0 on
     * success or -i for invalid argument i, excluding handle, when safe to write.
     */
    aclsolverStatus_t aclsolverDnCungtr(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int n,
                                        aclsolverFloatComplex* A, int lda, const aclsolverFloatComplex* tau,
                                        aclsolverFloatComplex* work, int lwork, int* devInfo);

    /**
     * @brief Query workspace for applying Q or Q^H; no device data is read.
     * @param handle Non-null solver handle.
     * @param side LEFT or RIGHT application; reflector order is m or n respectively.
     * @param trans N or C; non-conjugate transpose T is unsupported.
     * @param m Non-negative row count of C.
     * @param n Non-negative column count of C.
     * @param k Reflector count between zero and the reflector order.
     * @param A Read-only device column-major packed reflectors.
     * @param lda Reflector stride, at least max(1,order).
     * @param tau Read-only device reflector coefficients.
     * @param C Device column-major target matrix.
     * @param ldc Target stride, at least max(1,m).
     * @param lwork Host output workspace count in complex elements.
     * @return SUCCESS, INVALID_VALUE, HANDLE_IS_NULLPTR, or ARCH_MISMATCH on non-950 builds.
     */
    aclsolverStatus_t aclsolverCunmqr_bufferSize(aclsolverHandle_t handle, aclsolverSideMode_t side,
                                                 aclsolverOperation_t trans, int m, int n, int k,
                                                 const aclsolverFloatComplex* A, int lda,
                                                 const aclsolverFloatComplex* tau, const aclsolverFloatComplex* C,
                                                 int ldc, int* lwork);
    /**
     * @brief Apply Q or Q^H from the left or right, overwriting C.
     * @param handle Solver handle; synchronization follows aclsolverCgeqrf.
     * @param side LEFT or RIGHT application.
     * @param trans N or C; T is unsupported.
     * @param m Non-negative target row count.
     * @param n Non-negative target column count.
     * @param k Reflector count, at most m for LEFT or n for RIGHT; zero is a no-op.
     * @param A Read-only device packed reflectors; inactive storage is not read.
     * @param lda Column stride, at least max(1,reflector order).
     * @param tau Read-only device coefficients.
     * @param C Device input/output target; leading-dimension padding is preserved.
     * @param ldc Target stride, at least max(1,m).
     * @param work Device scratch from the matching workspace query; may be null when
     *             the query reports lwork == 0.
     * @param lwork Scratch size in complex elements.
     * @param devInfo Writable device status, zero or negative argument index excluding handle.
     * @return SUCCESS, INVALID_VALUE, HANDLE_IS_NULLPTR, a handle/stream error, or
     *         ARCH_MISMATCH for a non-null handle on non-950 builds.
     */
    aclsolverStatus_t aclsolverCunmqr(aclsolverHandle_t handle, aclsolverSideMode_t side, aclsolverOperation_t trans,
                                      int m, int n, int k, const aclsolverFloatComplex* A, int lda,
                                      const aclsolverFloatComplex* tau, aclsolverFloatComplex* C, int ldc,
                                      aclsolverFloatComplex* work, int lwork, int* devInfo);
    /**
     * @brief Query complex least-squares workspace in bytes; no device data is read.
     * @param handle Non-null solver handle.
     * @param m Row count, m >= n; both entries enforce m,n <= 4096.
     * @param n Non-negative column count, n <= 4096.
     * @param nrhs Non-negative right-hand side count, nrhs <= 128; exceeding the
     *             range (when m, n, nrhs are all non-zero) makes this query return
     *             INVALID_VALUE (the query writes no status buffer; the execute
     *             entry writes dinfo=-1 for m/n, -3 for nrhs).
     * @param dA Device column-major coefficient matrix.
     * @param ldda Coefficient stride, at least max(1,m).
     * @param dB Device column-major right-hand sides.
     * @param lddb Right-hand-side stride, at least max(1,m).
     * @param dX Device column-major solution matrix.
     * @param lddx Solution stride, at least max(1,n).
     * @param dwork Reserved device pointer; ignored by this query.
     * @param lwork_bytes Host output scratch size in bytes, unlike the QR element counts.
     * @return SUCCESS, INVALID_VALUE, HANDLE_IS_NULLPTR, or ARCH_MISMATCH on non-950 builds.
     */
    aclsolverStatus_t aclsolverCCgels_bufferSize(aclsolverHandle_t handle, int m, int n, int nrhs,
                                                 aclsolverFloatComplex* dA, int ldda, aclsolverFloatComplex* dB,
                                                 int lddb, aclsolverFloatComplex* dX, int lddx, void* dwork,
                                                 size_t* lwork_bytes);
    /**
     * @brief Solve a square or overdetermined complex least-squares problem using QR.
     * @param handle Solver handle; synchronization follows aclsolverCgeqrf.
     * @param m Row count, m >= n with m, n <= 4096; underdetermined problems are
     *          rejected even if m=0, and exceeding the range (with n, nrhs non-zero)
     *          returns INVALID_VALUE with dinfo=-1.
     * @param n Non-negative column count, n <= 4096; exceeding (with m, nrhs
     *          non-zero) returns INVALID_VALUE with dinfo=-1.
     * @param nrhs Non-negative right-hand-side count, nrhs <= 128; n=0 or nrhs=0
     *             is empty, and nrhs > 128 (with m, n non-zero) returns
     *             INVALID_VALUE with dinfo=-3.
     * @param dA Device coefficient matrix, overwritten with packed QR factors.
     * @param ldda Coefficient stride, at least max(1,m).
     * @param dB Read-only device right-hand sides.
     * @param lddb Right-hand-side stride, at least max(1,m).
     * @param dX Device output solution, n-by-nrhs; padding is preserved.
     * @param lddx Solution stride, at least max(1,n).
     * @param dWorkspace Device scratch from the matching query; no input/output overlap.
     * @param lwork_bytes Available scratch in bytes.
     * @param niter Host output iteration count, zero for this direct solver. Must not be
     *              null (null returns INVALID_VALUE with dinfo = -12, the 12th argument
     *              excluding handle).
     * @param dinfo Writable device status: zero, negative argument index excluding handle,
     *              or positive one-based zero-pivot position during back substitution.
     *              Must not be null (null returns INVALID_VALUE without writing any output).
     * @return SUCCESS (including numerical failure reported in dinfo), INVALID_VALUE,
     *         HANDLE_IS_NULLPTR, a handle/stream error, or ARCH_MISMATCH on non-950 builds.
     */
    aclsolverStatus_t aclsolverCCgels(aclsolverHandle_t handle, int m, int n, int nrhs, aclsolverFloatComplex* dA,
                                      int ldda, aclsolverFloatComplex* dB, int lddb, aclsolverFloatComplex* dX,
                                      int lddx, void* dWorkspace, size_t lwork_bytes, int* niter, int* dinfo);

    /**
     * @brief Query the workspace of the complex LU solver with iterative refinement, in bytes.
     *
     * No device data is read. Scalars are validated exactly like the execution entry.
     *
     * @param handle Non-null solver handle. The query does not consume its stream.
     * @param n Order of the square system. Non-negative; the usable range is bounded by the available memory.
     * @param nrhs Number of right-hand sides. Non-negative; the usable range is bounded by the available memory.
     * @param dA Device matrix A. Ignored by this query and may be null.
     * @param ldda Leading dimension of A, at least max(1, n).
     * @param dipiv Device pivot output. Ignored by this query and may be null.
     * @param dB Device right-hand sides. Ignored by this query and may be null.
     * @param lddb Leading dimension of B, at least max(1, n).
     * @param dX Device solution output. Ignored by this query and may be null.
     * @param lddx Leading dimension of X, at least max(1, n).
     * @param dwork Reserved for interface compatibility; ignored and may be null.
     * @param lwork_bytes Non-null Host output receiving the required workspace size in bytes.
     * @return SUCCESS, INVALID_VALUE for an invalid scalar or Host output pointer, INTERNAL_ERROR when the
     *         AIV core count cannot be queried, HANDLE_IS_NULLPTR, ARCH_MISMATCH on a non-Ascend 950 platform,
     *         or a handle error.
     */
    aclsolverStatus_t aclsolverDnCCgesv_bufferSize(aclsolverHandle_t handle, int n, int nrhs, aclsolverFloatComplex* dA,
                                                   int ldda, int* dipiv, aclsolverFloatComplex* dB, int lddb,
                                                   aclsolverFloatComplex* dX, int lddx, void* dwork,
                                                   size_t* lwork_bytes);
    /**
     * @brief Solve A * X = B for a square COMPLEX64 system with LU and iterative refinement.
     *
     * A is factored in a private workspace copy with partial pivoting. The solution is refined
     * until ||B - A*X||inf < sqrt(n) * ||X||inf * ||A||inf * eps or the residual is exactly zero.
     * dA is left unchanged when the refinement converges; dipiv then receives the 1-based pivot
     * rows of that factorization.
     *
     * @param handle Solver handle with a bound stream. Input validation synchronizes that stream.
     * @param n Order of the system, n >= 0; the usable range is bounded by the available memory.
     * @param nrhs Number of right-hand sides, nrhs >= 0; the usable range is bounded by the available memory.
     * @param dA Device column-major n-by-n input; unchanged unless niter is -5 or -50, when it receives L and U.
     * @param ldda Leading dimension of A, at least max(1, n).
     * @param dipiv Device output of n ints: row i was interchanged with row dipiv[i] (1-based).
     * @param dB Device column-major n-by-nrhs right-hand sides; the interface does not write to dB, except for the part
     *              that overlaps dA when dA is overwritten (niter is -5 or -50).
     * @param lddb Leading dimension of B, at least max(1, n).
     * @param dX Device column-major n-by-nrhs solution output. Untouched when dinfo > 0.
     * @param lddx Leading dimension of X, at least max(1, n).
     * @param dWorkspace Device scratch from the matching query; disjoint from all other buffers.
     * @param lwork_bytes Available scratch in bytes, at least the queried size.
     * @param niter Non-null Host int output. Positive: the number of residual assessments performed until
     *              convergence, at least 1; 1 means the first solution already met the criterion and no correction
     *              was applied. 0 for an empty problem. Negative when the solve failed: -3: the factorization failed,
     * which here means a zero pivot (dinfo > 0). -5: an overflow occurred during the computation, which here means a
     * non-finite residual. -50: 49 corrections were applied and the 50th residual assessment still did not converge.
     * 0 as well when the input is rejected for non-finite values, and when the call stops with an execution error
     * such as EXECUTION_FAILED. A call that fails the argument checks leaves niter unwritten.
     * @param dinfo Non-null writable Device int. 0 on success, -i for an invalid i-th argument
     *              (handle not counted), or i > 0 when U(i,i) is exactly zero.
     * @return SUCCESS when the system was solved, IRS_OUT_OF_RANGE when the solve failed (niter < 0),
     *         INVALID_VALUE, EXECUTION_FAILED, MAPPING_ERROR, INTERNAL_ERROR, HANDLE_IS_NULLPTR, ARCH_MISMATCH,
     *         or a handle error.
     */
    aclsolverStatus_t aclsolverDnCCgesv(aclsolverHandle_t handle, int n, int nrhs, aclsolverFloatComplex* dA, int ldda,
                                        int* dipiv, aclsolverFloatComplex* dB, int lddb, aclsolverFloatComplex* dX,
                                        int lddx, void* dWorkspace, size_t lwork_bytes, int* niter, int* dinfo);

    /**
     * @brief Query the workspace for a real symmetric Cholesky factorization on Ascend 950PR/950DT.
     *
     * No device work is launched. Workspace counts are float elements, not bytes.
     * Real Cholesky matrices are column major; unselected triangles and padding are preserved.
     * Compute calls and info writes are asynchronous on the handle stream. Check the host
     * status and synchronize the stream before reading outputs. A successful enqueue can
     * still report a numerical failure in info. Info is undefined after allocation or
     * execution failures. Invalid argument indices exclude handle; a null handle writes no info.
     * Calls sharing a handle must be serialized, and scratch streams must outlive the handle.
     * Non-950 builds return ARCH_MISMATCH without modifying outputs; a null handle is checked first.
     *
     * @param handle Solver handle created by aclsolverCreate; calls on one handle must be serialized.
     * @param uplo Select the LOWER or UPPER triangle.
     * @param n Matrix order, 0 <= n <= 4096.
     * @param A Device FLOAT32 matrix. The query does not access A and accepts nullptr.
     * @param lda Column stride in float elements, at least max(1,n).
     * @param Lwork Non-null host output count in float elements; zero means no workspace is required.
     * @return ACLSOLVER_STATUS_SUCCESS, ACLSOLVER_STATUS_INVALID_VALUE,
     *         ACLSOLVER_STATUS_HANDLE_IS_NULLPTR, or ACLSOLVER_STATUS_ARCH_MISMATCH.
     */
    aclsolverStatus_t aclsolverSpotrf_bufferSize(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int n, float* A,
                                                 int lda, int* Lwork);

    /**
     * @brief Factor a real symmetric positive definite matrix into L or U in place.
     * @param handle Initialized, caller-serialized solver handle; see aclsolverSpotrf_bufferSize for shared contracts.
     * @param uplo LOWER computes A=L*L^T; UPPER computes A=U^T*U.
     * @param n Matrix order, 0 <= n <= 4096; n=0 performs no matrix access.
     * @param A Device FLOAT32 matrix; selected triangle is overwritten. May be null for n=0.
     * @param lda Column stride in float elements, at least max(1,n); padding is preserved.
     * @param Workspace Device workspace; may be null when Lwork=0 and the queried count is zero.
     * @param Lwork Available workspace count in float elements, at least the queried count.
     * @param devInfo Device scalar: zero on success, positive first non-positive pivot (one based),
     *                or negative first invalid argument index excluding handle. Earlier factor columns are retained.
     * @return ACLSOLVER_STATUS_SUCCESS (including numerical failure reported in devInfo),
     *         ACLSOLVER_STATUS_INVALID_VALUE, ACLSOLVER_STATUS_EXECUTION_FAILED,
     *         ACLSOLVER_STATUS_HANDLE_IS_NULLPTR, or ACLSOLVER_STATUS_ARCH_MISMATCH.
     */
    aclsolverStatus_t aclsolverSpotrf(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int n, float* A, int lda,
                                      float* Workspace, int Lwork, int* devInfo);

    /**
     * @brief Solve the system represented by an existing real Cholesky factor; overwrite B with X.
     * @param handle Initialized, caller-serialized solver handle; see aclsolverSpotrf_bufferSize for shared contracts.
     * @param uplo Select the stored LOWER factor L or UPPER factor U; match the preceding factorization.
     * @param n Matrix order, 0 <= n <= 4096.
     * @param nrhs Right-hand side count, 0 <= nrhs <= 128; n=0 or nrhs=0 is empty.
     * @param A Read-only device FLOAT32 factor; may be null for an empty problem. The preceding
     *          factorization must have succeeded; this solve does not check positive definiteness or zero diagonals.
     * @param lda Factor column stride in float elements, at least max(1,n); all factor storage is preserved.
     * @param B Device column-major n-by-nrhs matrix, overwritten by X; may be null for an empty problem.
     * @param ldb B column stride in float elements, at least max(1,n); padding is preserved.
     * @param devInfo Device scalar, zero or negative first invalid argument index excluding handle.
     * @return ACLSOLVER_STATUS_SUCCESS, ACLSOLVER_STATUS_INVALID_VALUE, ACLSOLVER_STATUS_ALLOC_FAILED,
     *         ACLSOLVER_STATUS_EXECUTION_FAILED, ACLSOLVER_STATUS_HANDLE_IS_NULLPTR,
     *         or ACLSOLVER_STATUS_ARCH_MISMATCH. Internal scratch is retained until handle destruction.
     */
    aclsolverStatus_t aclsolverSpotrs(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int n, int nrhs,
                                      const float* A, int lda, float* B, int ldb, int* devInfo);

    /**
     * @brief Query workspace for the inverse from a real Cholesky factor, without device work.
     * @param handle Initialized, caller-serialized solver handle; see aclsolverSpotrf_bufferSize for shared contracts.
     * @param uplo Select the stored LOWER or UPPER factor.
     * @param n Matrix order, 0 <= n <= 4096.
     * @param A Device FLOAT32 factor. The query does not access A and accepts nullptr.
     * @param lda Column stride in float elements, at least max(1,n).
     * @param Lwork Non-null host output count in float elements; zero is returned for n=0.
     * @return ACLSOLVER_STATUS_SUCCESS, ACLSOLVER_STATUS_INVALID_VALUE,
     *         ACLSOLVER_STATUS_HANDLE_IS_NULLPTR, or ACLSOLVER_STATUS_ARCH_MISMATCH.
     */
    aclsolverStatus_t aclsolverSpotri_bufferSize(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int n, float* A,
                                                 int lda, int* Lwork);

    /**
     * @brief Form the selected triangle of the inverse from a real Cholesky factor in place.
     * @param handle Initialized, caller-serialized solver handle; see aclsolverSpotrf_bufferSize for shared contracts.
     * @param uplo Select the stored LOWER or UPPER factor and the inverse triangle to produce.
     * @param n Matrix order, 0 <= n <= 4096; n=0 performs no matrix access.
     * @param A Device FLOAT32 factor; selected triangle is overwritten. May be null for n=0.
     * @param lda Column stride in float elements, at least max(1,n); padding is preserved.
     * @param Workspace Device workspace; query aclsolverSpotri_bufferSize independently of factorization.
     *                  May be null when n=0 and Lwork=0.
     * @param Lwork Available workspace count in float elements, at least the queried count.
     * @param devInfo Device scalar: zero on success, positive first non-finite or non-positive factor
     *                diagonal (one based), or negative first invalid argument index excluding handle.
     *                A is unchanged when the input diagonal check fails.
     * @return ACLSOLVER_STATUS_SUCCESS (including numerical failure reported in devInfo),
     *         ACLSOLVER_STATUS_INVALID_VALUE, ACLSOLVER_STATUS_EXECUTION_FAILED,
     *         ACLSOLVER_STATUS_HANDLE_IS_NULLPTR, or ACLSOLVER_STATUS_ARCH_MISMATCH.
     */
    aclsolverStatus_t aclsolverSpotri(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int n, float* A, int lda,
                                      float* Workspace, int Lwork, int* devInfo);

    /**
     * @brief Factor a batch of real symmetric positive definite matrices in place using device pointer arrays.
     * @param handle Initialized, caller-serialized solver handle; see aclsolverSpotrf_bufferSize for shared contracts.
     * @param uplo Select the LOWER or UPPER triangle of every matrix.
     * @param n Matrix order, 0 <= n <= 4096.
     * @param Aarray Device array of device FLOAT32 matrix pointers, including separately allocated matrices.
     *               Selected triangles are overwritten; pointer slots, other triangles and padding are preserved.
     *               May be null for n=0 or batchSize=0. A null slot sets only its infoArray entry to -3.
     * @param lda Matrix column stride in float elements, at least max(1,n).
     * @param infoArray Device array of batchSize entries: zero, positive first non-positive pivot (one based),
     *                  or negative invalid argument index excluding handle. Host argument errors fill all entries
     *                  when batchSize>0; batchSize=0 writes none. A successful enqueue can include failed slots.
     * @param batchSize Non-negative batch count; matrices and internal scratch must fit available device memory.
     * @return ACLSOLVER_STATUS_SUCCESS, ACLSOLVER_STATUS_INVALID_VALUE, ACLSOLVER_STATUS_ALLOC_FAILED,
     *         ACLSOLVER_STATUS_EXECUTION_FAILED, ACLSOLVER_STATUS_HANDLE_IS_NULLPTR,
     *         or ACLSOLVER_STATUS_ARCH_MISMATCH. Internal scratch is retained until handle destruction.
     */
    aclsolverStatus_t aclsolverSpotrfBatched(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int n, float* Aarray[],
                                             int lda, int* infoArray, int batchSize);

    /**
     * @brief Solve a batch of real systems from Cholesky factors; overwrite each right-hand side with its solution.
     * @param handle Initialized, caller-serialized solver handle; see aclsolverSpotrf_bufferSize for shared contracts.
     * @param uplo Select the stored LOWER or UPPER factor of every matrix.
     * @param n Matrix order, 0 <= n <= 4096.
     * @param nrhs Must be 1 when n>0 and batchSize>0; empty problems accept any non-negative value.
     * @param Aarray Device array of read-only device factors. All factor storage and pointer slots are preserved.
     *               May be null for n=0 or batchSize=0; every factor must have been successfully computed.
     * @param lda Factor column stride in float elements, at least max(1,n).
     * @param Barray Device array of device right-hand sides, overwritten by their solutions; pointer slots are
     *               preserved. May be null for n=0 or batchSize=0. Output buffers must be disjoint.
     * @param ldb Right-hand side column stride in float elements, at least max(1,n); padding is preserved.
     * @param info Non-null writable Device int array whose length must hold batchSize slots; the entry
     *             validates the device range before any write. A writable info is required even for empty
     *             problems (n=0 or batchSize=0). Host argument errors write the same negative argument index
     *             excluding handle, numbered uplo,n,nrhs,Aarray,lda,Barray,ldb,info,batchSize, to all slots
     *             when batchSize>0, to info[0] only when batchSize<0, and write nothing when batchSize=0.
     *             A null Aarray slot sets info[0]=-4, otherwise a null Barray slot sets info[0]=-6; a passing
     *             slot check writes info[0]=0. Slot errors leave all right-hand sides intact.
     * @param batchSize Non-negative batch count, constrained by available device memory.
     * @return ACLSOLVER_STATUS_SUCCESS, ACLSOLVER_STATUS_INVALID_VALUE, ACLSOLVER_STATUS_EXECUTION_FAILED,
     *         ACLSOLVER_STATUS_HANDLE_IS_NULLPTR, or ACLSOLVER_STATUS_ARCH_MISMATCH.
     */
    aclsolverStatus_t aclsolverSpotrsBatched(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int n, int nrhs,
                                             float* Aarray[], int lda, float* Barray[], int ldb, int* info,
                                             int batchSize);

    /**
     * @brief Query the workspace size, in elements, required by aclsolverSgeqrf.
     *
     * A is not read, so passing nullptr is accepted: callers commonly query the size
     * before allocating A.
     *
     * @param handle Solver handle created by aclsolverCreate. Unused by the query.
     * @param m Number of rows of A; must be non-negative. Both this query and the execution
     *          entry are limited to at most 8192 rows by the kernel (see MaxRowsSupported)
     *          and reject a larger m with ACLSOLVER_STATUS_NOT_SUPPORTED.
     * @param n Number of columns of A; must be non-negative.
     * @param A Input matrix in column-major storage. Not read by this query.
     * @param lda Leading dimension of A; must be at least max(1, m).
     * @param Lwork Output workspace size counted in float elements. 0 when m or n is 0.
     * @return ACLSOLVER_STATUS_SUCCESS on success, ACLSOLVER_STATUS_INVALID_VALUE on an
     *         invalid argument, ACLSOLVER_STATUS_NOT_SUPPORTED when m exceeds 8192.
     */
    aclsolverStatus_t aclsolverSgeqrf_bufferSize(aclsolverHandle_t handle, int m, int n, float* A, int lda, int* Lwork);

    /**
     * @brief QR factorization of a general single-precision real matrix, A = Q * R.
     *
     * A uses column-major storage and any lda >= max(1, m) is accepted. R is an m-by-n upper
     * trapezoidal matrix (upper triangular when m == n). On return, entries whose row index
     * is no greater than their column index hold R, while entries below the diagonal hold the
     * Householder vector tails, with TAU[i] the scalar of the i-th reflector. The sign
     * convention follows LAPACK sgeqrf, so repeated runs on the same input are bit-wise
     * identical.
     *
     * @param handle Solver handle created by aclsolverCreate. The computation runs on the
     *               stream bound to the handle.
     * @param m Number of rows of A; must be non-negative. The kernel further limits m to at
     *          most 8192 (see MaxRowsSupported in the implementation); a larger m is rejected
     *          with ACLSOLVER_STATUS_NOT_SUPPORTED.
     * @param n Number of columns of A; must be non-negative.
     * @param A Input/output matrix in column-major storage, overwritten by R and V.
     *          Element magnitudes must satisfy 5e-20 < max|A| < 1.8e19. The panel
     *          factorization applies each reflector before normalizing it, which bounds the
     *          usable range on both sides: the in-panel dot products reach max|A|^2 (overflow
     *          above the upper bound) and the stored reflector scale is 1/max|A|^2 (overflow
     *          below the lower bound). Outside the window the output contains non-finite
     *          values, which callers can detect; no error code is returned. Both bounds were
     *          measured on Ascend950PR, and are roughly sqrt(FLT_MAX) and 1/sqrt(FLT_MAX).
     * @param lda Leading dimension of A; must be at least max(1, m).
     * @param TAU Device output array of at least min(m, n) float elements; for a non-empty
     *             problem it must be a non-null, writable allocation on the current device.
     *             Null is accepted only when m == 0 or n == 0.
     * @param Workspace Device workspace of at least Lwork float elements.
     * @param Lwork Workspace size in elements, as returned by aclsolverSgeqrf_bufferSize.
     * @param devInfo Device int32 output: 0 on success, -i when the i-th argument is
     *                invalid (the handle is not counted).
     * @return ACLSOLVER_STATUS_SUCCESS when the kernel is submitted, otherwise a status code.
     */
    aclsolverStatus_t aclsolverSgeqrf(aclsolverHandle_t handle, int m, int n, float* A, int lda, float* TAU,
                                      float* Workspace, int Lwork, int* devInfo);

    /**
     * @brief Query the workspace size, in elements, required by aclsolverSorgqr.
     *
     * A and tau are not read, so passing nullptr is accepted: callers commonly query the
     * size before allocating them.
     *
     * @param handle Solver handle created by aclsolverCreate. Unused by the query.
     * @param m Number of rows of Q; must be non-negative and at most 4096; a larger m is
     *          rejected with ACLSOLVER_STATUS_NOT_SUPPORTED.
     * @param n Number of columns of Q; must satisfy 0 <= n <= m.
     * @param k Number of elementary reflectors; must satisfy 0 <= k <= n.
     * @param A Householder representation from aclsolverSgeqrf. Not read by this query.
     * @param lda Leading dimension of A; must be at least max(1, m).
     * @param tau Reflector scalars of length k. Not read by this query.
     * @param lwork Output workspace size counted in float elements. 0 when m or n is 0.
     * @return ACLSOLVER_STATUS_SUCCESS on success, ACLSOLVER_STATUS_INVALID_VALUE on an
     *         invalid argument.
     */
    aclsolverStatus_t aclsolverSorgqr_bufferSize(aclsolverHandle_t handle, int m, int n, int k, const float* A, int lda,
                                                 const float* tau, int* lwork);

    /**
     * @brief Generate the first n columns of the orthogonal factor Q = H(1) H(2) ... H(k).
     *
     * The input is the Householder representation produced by aclsolverSgeqrf, not an
     * unfactored matrix. A uses column-major storage and any lda >= max(1, m) is accepted;
     * Q overwrites A. With k = 0 the result is the first n columns of the identity, which is
     * written out explicitly (matching LAPACK sorgqr).
     *
     * @param handle Solver handle created by aclsolverCreate. The computation runs on the
     *               stream bound to the handle.
     * @param m Number of rows of Q; must be non-negative and at most 4096; a larger m is
     *          rejected with ACLSOLVER_STATUS_NOT_SUPPORTED.
     * @param n Number of columns of Q; must satisfy 0 <= n <= m.
     * @param k Number of elementary reflectors; must satisfy 0 <= k <= n.
     * @param A Input/output matrix in column-major storage, overwritten by Q.
     * @param lda Leading dimension of A; must be at least max(1, m).
     * @param tau Input array of k reflector scalars from aclsolverSgeqrf.
     * @param work Device workspace of at least lwork float elements.
     * @param lwork Workspace size in elements, as returned by aclsolverSorgqr_bufferSize.
     * @param devInfo Device int32 output: 0 on success, -i when the i-th argument is
     *                invalid (the handle is not counted).
     * @return ACLSOLVER_STATUS_SUCCESS when the kernel is submitted, otherwise a status code.
     */
    aclsolverStatus_t aclsolverSorgqr(aclsolverHandle_t handle, int m, int n, int k, float* A, int lda,
                                      const float* tau, float* work, int lwork, int* devInfo);

    /**
     * @brief Query the Device workspace for aclsolverDnSorgtr on Ascend 950PR and 950DT.
     * A and tau may be null. On success the Host output lwork contains max(0, n - 1)
     * float elements. The query requires no stream and leaves lwork unchanged on error.
     */
    aclsolverStatus_t aclsolverDnSorgtr_bufferSize(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int n,
                                                   const float* A, int lda, const float* tau, int* lwork);

    /**
     * @brief Form the orthogonal matrix Q in place from Ssytrd reflectors.
     * A holds lda * n column-major Device elements, with n >= 0 and lda >= max(1, n).
     * LOWER uses H(1)...H(n-1) and UPPER uses H(n-1)...H(1). Padding and tau are preserved.
     * For n > 1, pass n - 1 Device scalars in tau and at least n - 1 elements in work.
     * A successful call enqueues work on the bound stream. Device devInfo receives 0 on
     * success or -i for invalid argument i, excluding handle, when safe to write.
     */
    aclsolverStatus_t aclsolverDnSorgtr(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int n, float* A, int lda,
                                        const float* tau, float* work, int lwork, int* devInfo);

    /**
     * @brief Query the workspace size, in elements, required by aclsolverSormqr.
     *
     * A, tau and C are not read, so passing nullptr is accepted: callers commonly query the
     * size before allocating them.
     *
     * @param handle Solver handle created by aclsolverCreate. Unused by the query.
     * @param side ACLSOLVER_SIDE_LEFT applies op(Q) from the left, ACLSOLVER_SIDE_RIGHT from
     *             the right.
     * @param trans ACLSOLVER_OP_N applies Q; ACLSOLVER_OP_T and ACLSOLVER_OP_C both apply Q
     *              transposed (identical for real data).
     * @param m Number of rows of C; must be non-negative.
     * @param n Number of columns of C; must be non-negative.
     * @param k Number of elementary reflectors; must satisfy 0 <= k <= nq, where nq is m for
     *          side LEFT and n for side RIGHT. For a non-empty problem, nq must not exceed 4096;
     *          when nq > 4096 both this query and aclsolverSormqr return
     *          ACLSOLVER_STATUS_NOT_SUPPORTED. If m, n or k is zero, the query returns lwork = 0
     *          before the nq check and the execution entry succeeds as a no-op.
     * @param A Householder representation from aclsolverSgeqrf with logical shape nq-by-k in
     *          column-major storage. Not read by this query.
     * @param lda Leading dimension of A; must be at least max(1, nq).
     * @param tau Reflector scalars of length k. Not read by this query.
     * @param C Matrix acted on by op(Q). Not read by this query.
     * @param ldc Leading dimension of C; must be at least max(1, m).
     * @param lwork Output workspace size counted in float elements. 0 when m, n or k is 0.
     * @return ACLSOLVER_STATUS_SUCCESS on success, ACLSOLVER_STATUS_INVALID_VALUE on an
     *         invalid argument.
     */
    aclsolverStatus_t aclsolverSormqr_bufferSize(aclsolverHandle_t handle, aclsolverSideMode_t side,
                                                 aclsolverOperation_t trans, int m, int n, int k, const float* A,
                                                 int lda, const float* tau, const float* C, int ldc, int* lwork);

    /**
     * @brief Multiply C by the orthogonal factor Q = H(1) H(2) ... H(k) of a QR factorization.
     *
     * Computes op(Q) * C for side LEFT and C * op(Q) for side RIGHT, overwriting C. The input
     * is the Householder representation produced by aclsolverSgeqrf, not an explicit Q. A and
     * C use column-major storage and any lda >= max(1, nq), ldc >= max(1, m) is accepted. With
     * k = 0 the operator is the identity and C is left unchanged.
     *
     * @param handle Solver handle created by aclsolverCreate. The computation runs on the
     *               stream bound to the handle.
     * @param side Side from which op(Q) is applied.
     * @param trans ACLSOLVER_OP_N applies Q; ACLSOLVER_OP_T and ACLSOLVER_OP_C both apply Q
     *              transposed (identical for real data).
     * @param m Number of rows of C; must be non-negative.
     * @param n Number of columns of C; must be non-negative.
     * @param k Number of elementary reflectors; must satisfy 0 <= k <= nq (nq is m for side
     *          LEFT and n for side RIGHT); nq must be at most 4096, otherwise the call is
     *          rejected with ACLSOLVER_STATUS_NOT_SUPPORTED.
     * @param A Input matrix in column-major storage holding the reflector vectors; its logical
     *          shape is nq-by-k (nq is m for side LEFT and n for side RIGHT).
     * @param lda Leading dimension of A; must be at least max(1, nq).
     * @param tau Input array of k reflector scalars from aclsolverSgeqrf.
     * @param C Input/output matrix in column-major storage, overwritten in place.
     * @param ldc Leading dimension of C; must be at least max(1, m).
     * @param work Device workspace of at least lwork float elements.
     * @param lwork Workspace size in elements, as returned by aclsolverSormqr_bufferSize.
     * @param devInfo Non-null device int32 output: 0 on success, -i when the i-th argument
     *                is invalid (the handle is not counted).
     * @return ACLSOLVER_STATUS_SUCCESS when the kernel is submitted, otherwise a status code.
     */
    aclsolverStatus_t aclsolverSormqr(aclsolverHandle_t handle, aclsolverSideMode_t side, aclsolverOperation_t trans,
                                      int m, int n, int k, const float* A, int lda, const float* tau, float* C, int ldc,
                                      float* work, int lwork, int* devInfo);

    /**
     * @brief Query the Device and Host workspace sizes in bytes for aclsolverDnXtrtri.
     *
     * A may be null. Both size outputs must be distinct writable Host addresses.
     * A nonempty matrix requires n * n elements of scratch space on the Device
     * for R_32F and C_32F or on the Host for R_64F and C_64F.
     */
    aclsolverStatus_t aclsolverDnXtrtri_bufferSize(aclsolverHandle_t handle, aclsolverFillMode_t uplo,
                                                   aclsolverDiagType_t diag, int64_t n, aclsolverDataType_t dataTypeA,
                                                   void* A, int64_t lda, size_t* workspaceInBytesOnDevice,
                                                   size_t* workspaceInBytesOnHost);

    /**
     * @brief Invert a triangular matrix in place on Ascend 950.
     *
     * A is a column-major Device matrix of order n >= 0 with lda >= max(1, n).
     * Only the selected triangle is accessed. The unit diagonal is implicit.
     * Use the byte sizes returned by aclsolverDnXtrtri_bufferSize. Unused buffers
     * may be null. FP32 runs asynchronously on the bound stream. FP64 synchronizes
     * the stream and uses double-precision Host arithmetic.
     * Device info receives 0 on success, the first one-based zero diagonal index
     * on singularity, or the negative argument index on invalid input (excluding handle).
     */
    aclsolverStatus_t aclsolverDnXtrtri(aclsolverHandle_t handle, aclsolverFillMode_t uplo, aclsolverDiagType_t diag,
                                        int64_t n, aclsolverDataType_t dataTypeA, void* A, int64_t lda,
                                        void* bufferOnDevice, size_t workspaceInBytesOnDevice, void* bufferOnHost,
                                        size_t workspaceInBytesOnHost, int* info);

    /**
     * @brief Query the workspace sizes, in bytes, required by aclsolverXlarft.
     *
     * V, tau and T are not read, so passing nullptr is accepted: callers commonly query the
     * sizes before allocating them. The host workspace is always 0 bytes for this
     * implementation.
     *
     * @param handle Solver handle created by aclsolverCreate. Unused by the query.
     * @param params Must be nullptr: this implementation ships no parameter object.
     * @param direct ACLSOLVER_DIRECT_FORWARD for H(1) H(2) ... H(k), ACLSOLVER_DIRECT_BACKWARD
     *               for H(k) ... H(2) H(1).
     * @param storev Must be ACLSOLVER_STOREV_COLUMNWISE.
     * @param n Order of the block reflector; must satisfy n >= k >= 0.
     * @param k Number of elementary reflectors, also the order of T; must be non-negative.
     * @param dataTypeV Element type of V; must be ACLSOLVER_R_32F.
     * @param V Reflector vectors in column-major storage. Not read by this query.
     * @param ldv Leading dimension of V; must be at least max(1, n) and at most INT32_MAX.
     * @param dataTypeTau Element type of tau; must be ACLSOLVER_R_32F.
     * @param tau Reflector scalars of length k. Not read by this query.
     * @param dataTypeT Element type of T; must be ACLSOLVER_R_32F.
     * @param T Output triangular factor. Not read by this query.
     * @param ldt Leading dimension of T; must be at least max(1, k) and at most INT32_MAX.
     * @param computeType Compute precision; must be ACLSOLVER_R_32F.
     * @param workspaceInBytesOnDevice Output device workspace size in bytes. 0 when n or k is 0.
     * @param workspaceInBytesOnHost Output host workspace size in bytes. Always 0.
     * @return ACLSOLVER_STATUS_SUCCESS on success, ACLSOLVER_STATUS_INVALID_VALUE on an invalid
     *         argument, ACLSOLVER_STATUS_NOT_SUPPORTED when the data types are not all FLOAT32
     *         or when n > 4096 / k > 256 for non-empty problems (same kernel limits as aclsolverXlarft, enforced here
     *         before workspace size derivation; valid empty problems return success with zero sizes).
     */
    aclsolverStatus_t aclsolverXlarft_bufferSize(aclsolverHandle_t handle, aclsolverParams_t params,
                                                 aclsolverDirectMode_t direct, aclsolverStorevMode_t storev, int64_t n,
                                                 int64_t k, aclsolverDataType_t dataTypeV, const void* V, int64_t ldv,
                                                 aclsolverDataType_t dataTypeTau, const void* tau,
                                                 aclsolverDataType_t dataTypeT, void* T, int64_t ldt,
                                                 aclsolverDataType_t computeType, size_t* workspaceInBytesOnDevice,
                                                 size_t* workspaceInBytesOnHost);

    /**
     * @brief Form the triangular factor T of a block reflector built from k elementary reflectors.
     *
     * With direct = FORWARD the block reflector is H(1) H(2) ... H(k) = I - V T V^T and T is
     * upper triangular; with BACKWARD it is H(k) ... H(2) H(1) and T is lower triangular. Only
     * the referenced triangle of T is written, matching LAPACK slarft; the other triangle is
     * left untouched. V uses column-major storage with the unit diagonal implicit: column i
     * has a 1 at row i (FORWARD) or at row n-k+i (BACKWARD), and the entries on the other side
     * of that 1 are not read. There is no devInfo output: argument errors are reported through
     * the return code only.
     *
     * @param handle Solver handle created by aclsolverCreate. The computation runs on the
     *               stream bound to the handle.
     * @param params Must be nullptr: this implementation ships no parameter object.
     * @param direct Order in which the reflectors are applied.
     * @param storev Must be ACLSOLVER_STOREV_COLUMNWISE.
     * @param n Order of the block reflector; must satisfy n >= k >= 0; n <= 4096 is required only when k > 0.
     * @param k Number of elementary reflectors; must satisfy 0 <= k <= min(n, 256).
     * @param dataTypeV Element type of V; must be ACLSOLVER_R_32F.
     * @param V Input reflector vectors in column-major storage.
     * @param ldv Leading dimension of V; must be at least max(1, n) and at most INT32_MAX.
     * @param dataTypeTau Element type of tau; must be ACLSOLVER_R_32F.
     * @param tau Input array of k reflector scalars.
     * @param dataTypeT Element type of T; must be ACLSOLVER_R_32F.
     * @param T Output k x k triangular factor in column-major storage.
     * @param ldt Leading dimension of T; must be at least max(1, k) and at most INT32_MAX.
     * @param computeType Compute precision; must be ACLSOLVER_R_32F.
     * @param bufferOnDevice Device workspace of at least workspaceInBytesOnDevice bytes; when n == 0 or k == 0,
     *                        the execution is empty and this pointer may be nullptr with size 0.
     * @param workspaceInBytesOnDevice Device workspace size in bytes, as returned by the query.
     * @param bufferOnHost Host workspace; unused, may be nullptr.
     * @param workspaceInBytesOnHost Host workspace size in bytes; always 0 for this
     *                               implementation.
     * @return ACLSOLVER_STATUS_SUCCESS when the kernel is submitted, otherwise a status code.
     */
    aclsolverStatus_t aclsolverXlarft(aclsolverHandle_t handle, aclsolverParams_t params, aclsolverDirectMode_t direct,
                                      aclsolverStorevMode_t storev, int64_t n, int64_t k, aclsolverDataType_t dataTypeV,
                                      const void* V, int64_t ldv, aclsolverDataType_t dataTypeTau, const void* tau,
                                      aclsolverDataType_t dataTypeT, void* T, int64_t ldt,
                                      aclsolverDataType_t computeType, void* bufferOnDevice,
                                      size_t workspaceInBytesOnDevice, void* bufferOnHost,
                                      size_t workspaceInBytesOnHost);

    /**
     * @brief Query the device workspace size, in bytes, required by aclsolverSSgels.
     *
     * dA, dB, dX and dwork are not read, so passing nullptr is accepted: callers commonly
     * query the size before allocating them.
     *
     * @param handle Solver handle created by aclsolverCreate; must not be nullptr.
     * @param m Number of rows of A; must satisfy m >= n >= 0. Both entries enforce m, n <= 4096
     *          for non-empty problems and return INVALID_VALUE if the limit is exceeded.
     * @param n Number of columns of A; must be non-negative and at most 4096 for non-empty problems.
     * @param nrhs Number of right-hand sides; must be non-negative, and at most 128
     *             for non-empty problems (m, n and nrhs all non-zero).
     * @param dA Coefficient matrix. Not read by this query.
     * @param ldda Leading dimension of dA; must be at least max(1, m).
     * @param dB Right-hand side matrix. Not read by this query.
     * @param lddb Leading dimension of dB; must be at least max(1, m).
     * @param dX Solution matrix. Not read by this query.
     * @param lddx Leading dimension of dX; must be at least max(1, n).
     * @param dwork Ignored, kept for signature compatibility.
     * @param lwork_bytes Output workspace size in bytes. 0 when m, n or nrhs is 0.
     * @return ACLSOLVER_STATUS_SUCCESS on success, ACLSOLVER_STATUS_INVALID_VALUE on an
     *         invalid argument.
     */
    aclsolverStatus_t aclsolverSSgels_bufferSize(aclsolverHandle_t handle, int m, int n, int nrhs, float* dA, int ldda,
                                                 float* dB, int lddb, float* dX, int lddx, void* dwork,
                                                 size_t* lwork_bytes);

    /**
     * @brief Solve the least squares problem min ||A X - B||_F for an m-by-n matrix with m >= n.
     *
     * The solution is computed by a QR factorization: A = Q R, then X = R^-1 (Q^T B)(1:n, :).
     *
     * A is assumed to have full column rank. If a diagonal element of R is exactly zero the
     * triangular solve follows IEEE semantics and propagates Inf/NaN into the affected
     * columns of dX, matching a BLAS strsm on a singular triangle; rank deficiency is NOT
     * reported through dinfo (unlike LAPACK sgels, whose info > 0 names the zero diagonal).
     * Callers that must detect rank deficiency should inspect dX for non-finite values.
     * All matrices use column-major storage and any ldda >= max(1, m), lddb >= max(1, m),
     * lddx >= max(1, n) is accepted. dA is overwritten by the factorization, dB is read only,
     * and dX must not alias dB. niter is a host scalar; this implementation performs a direct
     * QR solve with no iterative refinement, so it is always set to 0.
     *
     * @param handle Solver handle created by aclsolverCreate. The computation runs on the
     *               stream bound to the handle.
     * @param m Number of rows of A; must satisfy m >= n >= 0 and, for non-empty problems, m <= 4096.
     * @param n Number of columns of A; must be non-negative and at most 4096 for non-empty problems.
     * @param nrhs Number of right-hand sides; must be non-negative, and at most 128
     *             for non-empty problems (m, n and nrhs all non-zero).
     * @param dA Input/output matrix in column-major storage; its contents are destroyed.
     *           The internal QR step carries the same magnitude window as aclsolverSgeqrf:
     *           5e-20 < max|dA| < 1.8e19.
     * @param ldda Leading dimension of dA; must be at least max(1, m).
     * @param dB Input right-hand side matrix in column-major storage; not modified.
     * @param lddb Leading dimension of dB; must be at least max(1, m).
     * @param dX Output solution matrix (n by nrhs) in column-major storage. It must alias
     *           neither dB (dB is a read-only input) nor dA: the solve writes dX before it
     *           reads the triangular factor left in dA, so sharing either buffer silently
     *           corrupts the result. Both cases are rejected with dinfo = -8.
     * @param lddx Leading dimension of dX; must be at least max(1, n).
     * @param dWorkspace Device workspace of at least lwork_bytes bytes.
     * @param lwork_bytes Workspace size in bytes, as returned by aclsolverSSgels_bufferSize.
     * @param niter Host output: number of refinement iterations performed. Always 0 here.
     *              Must not be null (null writes dinfo = -12 and returns INVALID_VALUE).
     * @param dinfo Device int32 output: 0 on success, -i when the i-th argument is invalid
     *              (the handle is not counted). Must not be null (null returns INVALID_VALUE).
     * @return ACLSOLVER_STATUS_SUCCESS when the work is submitted, otherwise a status code.
     */
    aclsolverStatus_t aclsolverSSgels(aclsolverHandle_t handle, int m, int n, int nrhs, float* dA, int ldda, float* dB,
                                      int lddb, float* dX, int lddx, void* dWorkspace, size_t lwork_bytes, int* niter,
                                      int* dinfo);

    /**
     * @brief Create a Host parameter object for iterative refinement.
     *
     * The initial method is ACLSOLVER_IRS_REFINE_NOT_SET. The outer tolerance is automatic,
     * the inner tolerance is 1e-4, and both iteration limits are 50. Both precisions are initially unset.
     * Call aclsolverDnIRSParamsSetSolverPrecisions before setting either tolerance.
     * Call aclInit and aclrtSetDevice or set a current context before creation.
     * Call aclsolverDnIRSParamsDestroy after the last use of the object.
     *
     * @note Requires an active ACL context on Ascend 950PR/950DT. No solver handle or stream is needed.
     * @param params Writable Host address of a null aclsolverDnIRSParams_t. Unchanged on failure.
     * @return ACLSOLVER_STATUS_SUCCESS success
     *         ACLSOLVER_STATUS_ARCH_MISMATCH unsupported build target or runtime device
     *         ACLSOLVER_STATUS_NOT_INITIALIZED no valid current ACL context
     *         ACLSOLVER_STATUS_INVALID_VALUE null or Device output address, or *params is already set
     *         ACLSOLVER_STATUS_INTERNAL_ERROR output pointer attribute query failed
     *         ACLSOLVER_STATUS_ALLOC_FAILED parameter allocation failed
     */
    aclsolverStatus_t aclsolverDnIRSParamsCreate(aclsolverDnIRSParams_t* params);

    /**
     * @brief Release the Host memory of an IRS parameter object.
     *
     * Clear the caller's pointer after success. Do not use or destroy the object again.
     *
     * @note No current ACL context is required. A live object can be released after aclrtResetDevice
     *       or aclFinalize.
     * @param params A live object created by aclsolverDnIRSParamsCreate.
     * @return ACLSOLVER_STATUS_SUCCESS success
     *         ACLSOLVER_STATUS_ARCH_MISMATCH unsupported build target
     *         ACLSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED params is null on an Ascend 950 build
     */
    aclsolverStatus_t aclsolverDnIRSParamsDestroy(aclsolverDnIRSParams_t params);

    /**
     * @brief Store the main and lowest IRS precisions together on the Host.
     *
     * The setter records both values without checking whether a solver supports the combination.
     * Use a real or complex 32F or 64F main precision before setting either tolerance.
     *
     * @note Requires an active ACL context on Ascend 950PR/950DT. No solver handle or stream is needed.
     * @param params A live object created by aclsolverDnIRSParamsCreate.
     * @param mainPrecision The precision of the solver inputs and outputs.
     * @param lowestPrecision The lowest precision allowed during factorization.
     * @return ACLSOLVER_STATUS_SUCCESS both values were stored
     *         ACLSOLVER_STATUS_ARCH_MISMATCH unsupported build target or runtime device
     *         ACLSOLVER_STATUS_NOT_INITIALIZED no valid current ACL context
     *         ACLSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED params is null
     */
    aclsolverStatus_t aclsolverDnIRSParamsSetSolverPrecisions(aclsolverDnIRSParams_t params,
                                                              aclsolverPrecType_t mainPrecision,
                                                              aclsolverPrecType_t lowestPrecision);

    /**
     * @brief Select the iterative refinement method. A failed call preserves the current method.
     *
     * @note Requires an active ACL context on Ascend 950PR/950DT. No solver handle or stream is needed.
     * @param params A live object created by aclsolverDnIRSParamsCreate.
     * @param solver An aclsolverIRSRefinement_t value. ACLSOLVER_IRS_REFINE_NOT_SET clears the selection.
     * @return ACLSOLVER_STATUS_SUCCESS success
     *         ACLSOLVER_STATUS_ARCH_MISMATCH unsupported build target or runtime device
     *         ACLSOLVER_STATUS_NOT_INITIALIZED no valid current ACL context
     *         ACLSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED params is null
     *         ACLSOLVER_STATUS_IRS_PARAMS_INVALID unsupported refinement method
     */
    aclsolverStatus_t aclsolverDnIRSParamsSetRefinementSolver(aclsolverDnIRSParams_t params,
                                                              aclsolverIRSRefinement_t solver);

    /**
     * @brief Override the automatic outer convergence tolerance. A failed call preserves the current setting.
     *
     * Call aclsolverDnIRSParamsSetSolverPrecisions first.
     * An explicit zero is stored as zero and does not restore automatic selection.
     *
     * @note Requires an active ACL context on Ascend 950PR/950DT. No solver handle or stream is needed.
     * @param params A live object created by aclsolverDnIRSParamsCreate.
     * @param val Outer tolerance stored as supplied, including zero, negative values, infinities and NaN.
     * @return ACLSOLVER_STATUS_SUCCESS success
     *         ACLSOLVER_STATUS_ARCH_MISMATCH unsupported build target or runtime device
     *         ACLSOLVER_STATUS_NOT_INITIALIZED no valid current ACL context
     *         ACLSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED params is null
     *         ACLSOLVER_STATUS_INVALID_VALUE main precision is unset or is not real or complex 32F or 64F
     */
    aclsolverStatus_t aclsolverDnIRSParamsSetTol(aclsolverDnIRSParams_t params, double val);

    /**
     * @brief Set the inner tolerance for two-level refinement. A failed call preserves the current setting.
     *
     * Call aclsolverDnIRSParamsSetSolverPrecisions first.
     *
     * @note Requires an active ACL context on Ascend 950PR/950DT. No solver handle or stream is needed.
     * @param params A live object created by aclsolverDnIRSParamsCreate.
     * @param val Inner tolerance stored as supplied, including zero, negative values, infinities and NaN.
     *            The default is 1e-4.
     * @return ACLSOLVER_STATUS_SUCCESS success
     *         ACLSOLVER_STATUS_ARCH_MISMATCH unsupported build target or runtime device
     *         ACLSOLVER_STATUS_NOT_INITIALIZED no valid current ACL context
     *         ACLSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED params is null
     *         ACLSOLVER_STATUS_INVALID_VALUE main precision is unset or is not real or complex 32F or 64F
     */
    aclsolverStatus_t aclsolverDnIRSParamsSetTolInner(aclsolverDnIRSParams_t params, double val);

    /**
     * @brief Set the total iteration limit. If necessary, lower the inner limit to match.
     *
     * Increasing the total limit leaves the inner limit unchanged. A failed call preserves both limits.
     *
     * @note Requires an active ACL context on Ascend 950PR/950DT. No solver handle or stream is needed.
     * @param params A live object created by aclsolverDnIRSParamsCreate.
     * @param maxIters Total iteration limit. All int values are accepted, including zero and negative values.
     *                 The default is 50.
     * @return ACLSOLVER_STATUS_SUCCESS success
     *         ACLSOLVER_STATUS_ARCH_MISMATCH unsupported build target or runtime device
     *         ACLSOLVER_STATUS_NOT_INITIALIZED no valid current ACL context
     *         ACLSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED params is null
     */
    aclsolverStatus_t aclsolverDnIRSParamsSetMaxIters(aclsolverDnIRSParams_t params, int maxIters);

    /**
     * @brief Set the inner limit for two-level refinement. A failed call preserves the current setting.
     *
     * @note Requires an active ACL context on Ascend 950PR/950DT. No solver handle or stream is needed.
     * @param params A live object created by aclsolverDnIRSParamsCreate.
     * @param maxItersInner Any integer no greater than the current total limit. The default is 50.
     * @return ACLSOLVER_STATUS_SUCCESS success
     *         ACLSOLVER_STATUS_ARCH_MISMATCH unsupported build target or runtime device
     *         ACLSOLVER_STATUS_NOT_INITIALIZED no valid current ACL context
     *         ACLSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED params is null
     *         ACLSOLVER_STATUS_IRS_PARAMS_INVALID maxItersInner exceeds the total limit
     */
    aclsolverStatus_t aclsolverDnIRSParamsSetMaxItersInner(aclsolverDnIRSParams_t params, int maxItersInner);

    /**
     * @brief Read the current total iteration limit, initially 50.
     *
     * @note Requires an active ACL context on Ascend 950PR/950DT. No solver handle or stream is needed.
     * @param params A live object created by aclsolverDnIRSParamsCreate.
     * @param maxIters Writable Host address for the total limit. The output is unchanged on failure.
     * @return ACLSOLVER_STATUS_SUCCESS success
     *         ACLSOLVER_STATUS_ARCH_MISMATCH unsupported build target or runtime device
     *         ACLSOLVER_STATUS_NOT_INITIALIZED no valid current ACL context
     *         ACLSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED params is null
     *         ACLSOLVER_STATUS_INVALID_VALUE null or Device output address
     *         ACLSOLVER_STATUS_INTERNAL_ERROR output pointer attribute query failed
     */
    aclsolverStatus_t aclsolverDnIRSParamsGetMaxIters(aclsolverDnIRSParams_t params, int* maxIters);

    /**
     * @brief Create an iterative refinement result object on the Host.
     *
     * The object collects the iteration counts, iteration limit and residual history of one
     * iterative refinement solve. A newly created object reports zero iterations, a zero
     * iteration limit and no residual history until a solver populates it. Call
     * aclsolverDnIRSInfosDestroy after the last use.
     *
     * @note Requires an active ACL context on Ascend 950PR/950DT. No solver handle or stream is needed.
     * @param infos Writable Host address of a null aclsolverDnIRSInfos_t. Unchanged on failure.
     * @return ACLSOLVER_STATUS_SUCCESS success
     *         ACLSOLVER_STATUS_ARCH_MISMATCH unsupported build target or runtime device
     *         ACLSOLVER_STATUS_NOT_INITIALIZED no valid current ACL context
     *         ACLSOLVER_STATUS_INVALID_VALUE null or Device output address, or *infos is already set
     *         ACLSOLVER_STATUS_INTERNAL_ERROR output pointer attribute query failed
     *         ACLSOLVER_STATUS_ALLOC_FAILED result allocation failed
     */
    aclsolverStatus_t aclsolverDnIRSInfosCreate(aclsolverDnIRSInfos_t* infos);

    /**
     * @brief Release the Host memory of an iterative refinement result object.
     *
     * Releases the object and any residual history buffer owned by it. Clear the caller's
     * pointer after success. Do not use or destroy the object again.
     *
     * @note No current ACL context is required. A live object can be released after aclrtResetDevice
     *       or aclFinalize.
     * @param infos A live object created by aclsolverDnIRSInfosCreate.
     * @return ACLSOLVER_STATUS_SUCCESS success
     *         ACLSOLVER_STATUS_ARCH_MISMATCH unsupported build target
     *         ACLSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED infos is null on an Ascend 950 build
     */
    aclsolverStatus_t aclsolverDnIRSInfosDestroy(aclsolverDnIRSInfos_t infos);

    /**
     * @brief Read the total number of iterations performed by an IRS solve, initially zero.
     *
     * @note Requires an active ACL context on Ascend 950PR/950DT. No solver handle or stream is needed.
     * @param infos A live object created by aclsolverDnIRSInfosCreate.
     * @param niters Writable Host address for the total iteration count. The output is unchanged on failure.
     * @return ACLSOLVER_STATUS_SUCCESS success
     *         ACLSOLVER_STATUS_ARCH_MISMATCH unsupported build target or runtime device
     *         ACLSOLVER_STATUS_NOT_INITIALIZED no valid current ACL context
     *         ACLSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED infos is null
     *         ACLSOLVER_STATUS_INVALID_VALUE null or Device output address
     *         ACLSOLVER_STATUS_INTERNAL_ERROR output pointer attribute query failed
     */
    aclsolverStatus_t aclsolverDnIRSInfosGetNiters(aclsolverDnIRSInfos_t infos, int* niters);

    /**
     * @brief Read the number of outer refinement iterations of an IRS solve, initially zero.
     *
     * @note Requires an active ACL context on Ascend 950PR/950DT. No solver handle or stream is needed.
     * @param infos A live object created by aclsolverDnIRSInfosCreate.
     * @param outerNiters Writable Host address for the outer iteration count. Unchanged on failure.
     * @return ACLSOLVER_STATUS_SUCCESS success
     *         ACLSOLVER_STATUS_ARCH_MISMATCH unsupported build target or runtime device
     *         ACLSOLVER_STATUS_NOT_INITIALIZED no valid current ACL context
     *         ACLSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED infos is null
     *         ACLSOLVER_STATUS_INVALID_VALUE null or Device output address
     *         ACLSOLVER_STATUS_INTERNAL_ERROR output pointer attribute query failed
     */
    aclsolverStatus_t aclsolverDnIRSInfosGetOuterNiters(aclsolverDnIRSInfos_t infos, int* outerNiters);

    /**
     * @brief Read the iteration limit that was in effect for an IRS solve, initially zero.
     *
     * Separate from aclsolverDnIRSParamsGetMaxIters, which returns the current parameter setting.
     *
     * @note Requires an active ACL context on Ascend 950PR/950DT. No solver handle or stream is needed.
     * @param infos A live object created by aclsolverDnIRSInfosCreate.
     * @param maxIters Writable Host address for the iteration limit. Unchanged on failure.
     * @return ACLSOLVER_STATUS_SUCCESS success
     *         ACLSOLVER_STATUS_ARCH_MISMATCH unsupported build target or runtime device
     *         ACLSOLVER_STATUS_NOT_INITIALIZED no valid current ACL context
     *         ACLSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED infos is null
     *         ACLSOLVER_STATUS_INVALID_VALUE null or Device output address
     *         ACLSOLVER_STATUS_INTERNAL_ERROR output pointer attribute query failed
     */
    aclsolverStatus_t aclsolverDnIRSInfosGetMaxIters(aclsolverDnIRSInfos_t infos, int* maxIters);

    /**
     * @brief Request that an IRS solve record its residual convergence history in this object.
     *
     * @note Requires an active ACL context on Ascend 950PR/950DT. No solver handle or stream is needed.
     * @param infos A live object created by aclsolverDnIRSInfosCreate.
     * @return ACLSOLVER_STATUS_SUCCESS success
     *         ACLSOLVER_STATUS_ARCH_MISMATCH unsupported build target or runtime device
     *         ACLSOLVER_STATUS_NOT_INITIALIZED no valid current ACL context
     *         ACLSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED infos is null
     */
    aclsolverStatus_t aclsolverDnIRSInfosRequestResidual(aclsolverDnIRSInfos_t infos);

    /**
     * @brief Get the residual convergence history recorded by an IRS solve.
     *
     * The residual history is available only after aclsolverDnIRSInfosRequestResidual has been
     * called. A successful query returns nullptr until a solver publishes history to the object;
     * the returned pointer is owned by infos and remains valid until the next solve or Destroy.
     * The output is unchanged on failure.
     *
     * @note Requires an active ACL context on Ascend 950PR/950DT. No solver handle or stream is needed.
     * @param infos A live object created by aclsolverDnIRSInfosCreate.
     * @param residualHistory Writable Host address receiving the history pointer. Unchanged on failure.
     * @return ACLSOLVER_STATUS_SUCCESS success
     *         ACLSOLVER_STATUS_ARCH_MISMATCH unsupported build target or runtime device
     *         ACLSOLVER_STATUS_NOT_INITIALIZED no valid current ACL context
     *         ACLSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED infos is null
     *         ACLSOLVER_STATUS_INVALID_VALUE null or Device output address, or
     *                                      aclsolverDnIRSInfosRequestResidual was not called
     *         ACLSOLVER_STATUS_INTERNAL_ERROR output pointer attribute query failed
     */
    aclsolverStatus_t aclsolverDnIRSInfosGetResidualHistory(aclsolverDnIRSInfos_t infos, void** residualHistory);

#ifdef __cplusplus
}
#endif

/*! \brief Eigenvector computation mode for Hermitian eigensolver APIs. */
typedef enum
{
    ACLSOLVER_EIG_MODE_NOVECTOR = 0,
    ACLSOLVER_EIG_MODE_VECTOR = 1
} aclsolverEigMode_t;

#ifdef __cplusplus
extern "C"
{
#endif

    /**
     * @brief Query the in-place reduction workspace (zero elements).
     */
    aclsolverStatus_t aclsolverDnSgebrd_bufferSize(aclsolverHandle_t handle, int m, int n, int* lwork);
    /**
     * @brief Reduce column-major A to upper (m >= n) or lower bidiagonal form. D and E are real.
     * A stores the reflectors, tauq and taup store their coefficients. devInfo is a device scalar.
     */
    aclsolverStatus_t aclsolverDnSgebrd(aclsolverHandle_t handle, int m, int n, float* A, int lda, float* D, float* E,
                                        float* tauq, float* taup, float* work, int lwork, int* devInfo);
    /**
     * @brief Query the in-place factor generation workspace (zero elements).
     */
    aclsolverStatus_t aclsolverDnSorgbr_bufferSize(aclsolverHandle_t handle, aclsolverSideMode_t side, int m, int n,
                                                   int k, const float* A, int lda, const float* tau, int* lwork);
    /**
     * @brief Overwrite packed reflectors with Q (LEFT, tauq) or the adjoint of P (RIGHT, taup).
     * k is the original column count for Q and the original row count for P.
     */
    aclsolverStatus_t aclsolverDnSorgbr(aclsolverHandle_t handle, aclsolverSideMode_t side, int m, int n, int k,
                                        float* A, int lda, const float* tau, float* work, int lwork, int* devInfo);
    /**
     * @brief Return device workspace in scalar elements for the whole batch. Data pointers may be null.
     */
    aclsolverStatus_t aclsolverDnSgesvdaStridedBatched_bufferSize(aclsolverHandle_t handle, aclsolverEigMode_t jobz,
                                                                  int rank, int m, int n, const float* A, int lda,
                                                                  long long strideA, const float* S, long long strideS,
                                                                  const float* U, int ldu, long long strideU,
                                                                  const float* V, int ldv, long long strideV,
                                                                  int* lwork, int batchSize);
    /**
     * @brief Compute the leading rank singular triplets for column-major matrices with m >= n.
     * Strides count elements. V contains right singular vectors. devInfo has batchSize entries.
     * A non-null Host h_RnrmF requests a synchronized residual readback for every matrix.
     */
    aclsolverStatus_t aclsolverDnSgesvdaStridedBatched(aclsolverHandle_t handle, aclsolverEigMode_t jobz, int rank,
                                                       int m, int n, const float* A, int lda, long long strideA,
                                                       float* S, long long strideS, float* U, int ldu,
                                                       long long strideU, float* V, int ldv, long long strideV,
                                                       float* work, int lwork, int* devInfo, double* h_RnrmF,
                                                       int batchSize);
    /**
     * @brief Query the in-place reduction workspace (zero elements).
     */
    aclsolverStatus_t aclsolverDnCgebrd_bufferSize(aclsolverHandle_t handle, int m, int n, int* lwork);
    /**
     * @brief Reduce column-major A to upper (m >= n) or lower bidiagonal form. D and E are real.
     * A stores the reflectors, tauq and taup store their coefficients. devInfo is a device scalar.
     */
    aclsolverStatus_t aclsolverDnCgebrd(aclsolverHandle_t handle, int m, int n, aclsolverFloatComplex* A, int lda,
                                        float* D, float* E, aclsolverFloatComplex* tauq, aclsolverFloatComplex* taup,
                                        aclsolverFloatComplex* work, int lwork, int* devInfo);
    /**
     * @brief Query the in-place factor generation workspace (zero elements).
     */
    aclsolverStatus_t aclsolverDnCungbr_bufferSize(aclsolverHandle_t handle, aclsolverSideMode_t side, int m, int n,
                                                   int k, const aclsolverFloatComplex* A, int lda,
                                                   const aclsolverFloatComplex* tau, int* lwork);
    /**
     * @brief Overwrite packed reflectors with Q (LEFT, tauq) or the adjoint of P (RIGHT, taup).
     * k is the original column count for Q and the original row count for P.
     */
    aclsolverStatus_t aclsolverDnCungbr(aclsolverHandle_t handle, aclsolverSideMode_t side, int m, int n, int k,
                                        aclsolverFloatComplex* A, int lda, const aclsolverFloatComplex* tau,
                                        aclsolverFloatComplex* work, int lwork, int* devInfo);
    /**
     * @brief Return device workspace in scalar elements for the whole batch. Data pointers may be null.
     */
    aclsolverStatus_t aclsolverDnCgesvdaStridedBatched_bufferSize(
        aclsolverHandle_t handle, aclsolverEigMode_t jobz, int rank, int m, int n, const aclsolverFloatComplex* A,
        int lda, long long strideA, const float* S, long long strideS, const aclsolverFloatComplex* U, int ldu,
        long long strideU, const aclsolverFloatComplex* V, int ldv, long long strideV, int* lwork, int batchSize);
    /**
     * @brief Compute the leading rank singular triplets for column-major matrices with m >= n.
     * Strides count elements. V contains right singular vectors. devInfo has batchSize entries.
     * A non-null Host h_RnrmF requests a synchronized residual readback for every matrix.
     */
    aclsolverStatus_t aclsolverDnCgesvdaStridedBatched(aclsolverHandle_t handle, aclsolverEigMode_t jobz, int rank,
                                                       int m, int n, const aclsolverFloatComplex* A, int lda,
                                                       long long strideA, float* S, long long strideS,
                                                       aclsolverFloatComplex* U, int ldu, long long strideU,
                                                       aclsolverFloatComplex* V, int ldv, long long strideV,
                                                       aclsolverFloatComplex* work, int lwork, int* devInfo,
                                                       double* h_RnrmF, int batchSize);

    /**
     * Query the Device workspace for aclsolverDnSsyevj on Ascend 950. The Host output lwork
     * counts float elements. A and W are not accessed and may be NULL. Requires n >= 0,
     * lda >= max(1,n) and a Host params object created by aclsolverDnCreateSyevjInfo.
     */
    aclsolverStatus_t aclsolverDnSsyevj_bufferSize(aclsolverHandle_t handle, aclsolverEigMode_t jobz,
                                                   aclsolverFillMode_t uplo, int n, const float* A, int lda,
                                                   const float* W, int* lwork, aclsolverSyevjInfo_t params);

    /**
     * Solve A Q = Q diag(W) for a real symmetric column-major matrix on Ascend 950.
     * Only the specified triangle of A is read. VECTOR returns the corresponding orthonormal
     * columns in A. NOVECTOR leaves A unspecified. W is always sorted in ascending order.
     * A, W, work and info are non-overlapping Device buffers. For n == 0 only info is required.
     * The call synchronizes the bound stream and records the residual and sweep count in params.
     * info is 0 on convergence, n+1 on nonconvergence, or -i for an invalid argument excluding
     * handle when info is usable. Nonconvergence returns ACLSOLVER_STATUS_SUCCESS.
     */
    aclsolverStatus_t aclsolverDnSsyevj(aclsolverHandle_t handle, aclsolverEigMode_t jobz, aclsolverFillMode_t uplo,
                                        int n, float* A, int lda, float* W, float* work, int lwork, int* info,
                                        aclsolverSyevjInfo_t params);

    /**
     * Query Device workspace for aclsolverDnCheevj on Ascend 950. Host output lwork counts
     * aclsolverFloatComplex elements. A and W may be NULL. Requires n >= 0, lda >= max(1,n)
     * and a Host params object created by aclsolverDnCreateSyevjInfo.
     */
    aclsolverStatus_t aclsolverDnCheevj_bufferSize(aclsolverHandle_t handle, aclsolverEigMode_t jobz,
                                                   aclsolverFillMode_t uplo, int n, const aclsolverFloatComplex* A,
                                                   int lda, const float* W, int* lwork, aclsolverSyevjInfo_t params);

    /**
     * Solve A Q = Q diag(W) for a column-major FP32 Hermitian matrix on Ascend 950.
     * Read only the selected triangle and the real diagonal. W receives ascending real
     * eigenvalues. VECTOR returns the corresponding orthonormal columns in A.
     * A, W, work and info are disjoint Device buffers. For n == 0 only info is required.
     * The call synchronizes the bound stream and records residual and sweeps in params.
     * info is 0 on convergence, n+1 on nonconvergence or -i for an invalid argument
     * excluding handle when info is usable.
     */
    aclsolverStatus_t aclsolverDnCheevj(aclsolverHandle_t handle, aclsolverEigMode_t jobz, aclsolverFillMode_t uplo,
                                        int n, aclsolverFloatComplex* A, int lda, float* W, aclsolverFloatComplex* work,
                                        int lwork, int* info, aclsolverSyevjInfo_t params);

    /**
     * Query the total Device workspace for aclsolverDnSsyevjBatched on Ascend 950.
     * Host output lwork counts float elements. A and W may be NULL. Requires n >= 0,
     * lda >= max(1,n), batchSize >= 0 and a valid Host params object.
     */
    aclsolverStatus_t aclsolverDnSsyevjBatched_bufferSize(aclsolverHandle_t handle, aclsolverEigMode_t jobz,
                                                          aclsolverFillMode_t uplo, int n, const float* A, int lda,
                                                          const float* W, int* lwork, aclsolverSyevjInfo_t params,
                                                          int batchSize);

    /**
     * Solve batchSize real symmetric eigenproblems on the bound stream. Matrix k starts at
     * A + k*lda*n in column-major storage. Only the selected triangle is read. W + k*n
     * receives its eigenvalues in ascending order unless XsyevjSetSortEig disables sorting.
     * VECTOR returns matching orthonormal columns in A. NOVECTOR leaves A unspecified.
     * A, W, work and info are disjoint Device buffers. Synchronize before reading results.
     * info[k] is 0 on convergence or n+1 otherwise. Invalid arguments set info[0] to -i
     * (excluding handle) when writable. Residual and sweep queries are unsupported.
     */
    aclsolverStatus_t aclsolverDnSsyevjBatched(aclsolverHandle_t handle, aclsolverEigMode_t jobz,
                                               aclsolverFillMode_t uplo, int n, float* A, int lda, float* W,
                                               float* work, int lwork, int* info, aclsolverSyevjInfo_t params,
                                               int batchSize);

    /**
     * Query the total Device workspace for aclsolverDnCheevjBatched on Ascend 950.
     * Host output lwork counts aclsolverFloatComplex elements. A and W may be NULL.
     * Requires n >= 0, lda >= max(1,n), batchSize >= 0 and a valid Host params object.
     * For n <= 1 or batchSize == 0 the workspace size is zero and work may be NULL.
     */
    aclsolverStatus_t aclsolverDnCheevjBatched_bufferSize(aclsolverHandle_t handle, aclsolverEigMode_t jobz,
                                                          aclsolverFillMode_t uplo, int n,
                                                          const aclsolverFloatComplex* A, int lda, const float* W,
                                                          int* lwork, aclsolverSyevjInfo_t params, int batchSize);

    /**
     * Solve packed column-major FP32 Hermitian eigenproblems on the bound stream. Matrix k
     * starts at A + k*lda*n. Only the selected triangle and real diagonal are read. W + k*n
     * receives ascending eigenvalues unless XsyevjSetSortEig disables sorting. VECTOR writes
     * matching orthonormal columns to A. NOVECTOR leaves A unspecified. A, W, work and info
     * are disjoint Device buffers. Synchronize before reading results or freeing buffers.
     * info[k] is 0 on convergence or n+1 otherwise. Invalid arguments set info[0] to -i
     * (excluding handle) when writable. Residual and sweep queries are unsupported.
     */
    aclsolverStatus_t aclsolverDnCheevjBatched(aclsolverHandle_t handle, aclsolverEigMode_t jobz,
                                               aclsolverFillMode_t uplo, int n, aclsolverFloatComplex* A, int lda,
                                               float* W, aclsolverFloatComplex* work, int lwork, int* info,
                                               aclsolverSyevjInfo_t params, int batchSize);

    /**
     * @brief Query single-matrix real Jacobi SVD workspace in float elements.
     *
     * Device data pointers are accepted for ABI compatibility but are never read and may be null.
     * params and lwork are required Host pointers. A bound stream is not required.
     */
    aclsolverStatus_t aclsolverDnSgesvdj_bufferSize(aclsolverHandle_t handle, aclsolverEigMode_t jobz, int econ, int m,
                                                    int n, const float* A, int lda, const float* S, const float* U,
                                                    int ldu, const float* V, int ldv, int* lwork,
                                                    aclsolverGesvdjInfo_t params);

    /**
     * @brief Compute A=U*Sigma*V^T for a real column-major Device matrix using one-sided Jacobi.
     *
     * jobz=N computes only min(m,n) descending singular values; jobz=V also writes U and V.
     * econ=0 writes m-by-m U and n-by-n V, while econ=1 writes m-by-min(m,n) U and
     * n-by-min(m,n) V. The output is V, not V^T. lda>=max(1,m), ldu>=max(1,m), and
     * ldv>=max(1,n). Padding is preserved. A may be destroyed. All data buffers, work and
     * info are disjoint Device allocations; params is a Host object. work is measured in
     * floats. info is zero on success, min(m,n)+1 on non-convergence, or a negative argument
     * index (excluding handle) for an argument error. This call synchronizes the bound stream
     * before publishing residual and executed sweeps in params.
     */
    aclsolverStatus_t aclsolverDnSgesvdj(aclsolverHandle_t handle, aclsolverEigMode_t jobz, int econ, int m, int n,
                                         float* A, int lda, float* S, float* U, int ldu, float* V, int ldv, float* work,
                                         int lwork, int* info, aclsolverGesvdjInfo_t params);

    /** Query single-matrix complex Jacobi SVD workspace in aclsolverFloatComplex elements. */
    aclsolverStatus_t aclsolverDnCgesvdj_bufferSize(aclsolverHandle_t handle, aclsolverEigMode_t jobz, int econ, int m,
                                                    int n, const aclsolverFloatComplex* A, int lda, const float* S,
                                                    const aclsolverFloatComplex* U, int ldu,
                                                    const aclsolverFloatComplex* V, int ldv, int* lwork,
                                                    aclsolverGesvdjInfo_t params);

    /**
     * @brief Compute A=U*Sigma*V^H for a complex column-major Device matrix using one-sided Jacobi.
     *
     * Singular values are real floats. Shapes, jobz, econ, leading dimensions, workspace,
     * info and result publication follow aclsolverDnSgesvdj. The output is V, not V^H.
     */
    aclsolverStatus_t aclsolverDnCgesvdj(aclsolverHandle_t handle, aclsolverEigMode_t jobz, int econ, int m, int n,
                                         aclsolverFloatComplex* A, int lda, float* S, aclsolverFloatComplex* U, int ldu,
                                         aclsolverFloatComplex* V, int ldv, aclsolverFloatComplex* work, int lwork,
                                         int* info, aclsolverGesvdjInfo_t params);

    /**
     * @brief Query real batched Jacobi SVD workspace in float elements.
     *
     * m and n must be in [0,32] and batchSize must be non-negative. Device data pointers
     * are not read and may be null. The result is the total workspace for the whole batch.
     */
    aclsolverStatus_t aclsolverDnSgesvdjBatched_bufferSize(aclsolverHandle_t handle, aclsolverEigMode_t jobz, int m,
                                                           int n, const float* A, int lda, const float* S,
                                                           const float* U, int ldu, const float* V, int ldv, int* lwork,
                                                           aclsolverGesvdjInfo_t params, int batchSize);

    /**
     * @brief Compute full Jacobi SVD of contiguous same-shaped real Device matrices.
     *
     * Matrix k starts at A+lda*n*k, S+min(m,n)*k, U+ldu*m*k and V+ldv*n*k. U is m-by-m
     * and V is n-by-n; there is no econ mode. info has one integer per matrix. params->sortEig
     * selects descending singular values when nonzero and preserves the unsorted Jacobi order
     * when zero. A subsequent residual or sweeps query returns NOT_SUPPORTED. A zero batch
     * accesses no data or info buffer. Other buffer and error rules follow aclsolverDnSgesvdj,
     * except that batched execution does not synchronize the stream.
     */
    aclsolverStatus_t aclsolverDnSgesvdjBatched(aclsolverHandle_t handle, aclsolverEigMode_t jobz, int m, int n,
                                                float* A, int lda, float* S, float* U, int ldu, float* V, int ldv,
                                                float* work, int lwork, int* info, aclsolverGesvdjInfo_t params,
                                                int batchSize);

    /** Query complex batched Jacobi SVD workspace in aclsolverFloatComplex elements. */
    aclsolverStatus_t aclsolverDnCgesvdjBatched_bufferSize(aclsolverHandle_t handle, aclsolverEigMode_t jobz, int m,
                                                           int n, const aclsolverFloatComplex* A, int lda,
                                                           const float* S, const aclsolverFloatComplex* U, int ldu,
                                                           const aclsolverFloatComplex* V, int ldv, int* lwork,
                                                           aclsolverGesvdjInfo_t params, int batchSize);

    /** Compute full Jacobi SVD of contiguous complex Device matrices; see aclsolverDnSgesvdjBatched. */
    aclsolverStatus_t aclsolverDnCgesvdjBatched(aclsolverHandle_t handle, aclsolverEigMode_t jobz, int m, int n,
                                                aclsolverFloatComplex* A, int lda, float* S, aclsolverFloatComplex* U,
                                                int ldu, aclsolverFloatComplex* V, int ldv, aclsolverFloatComplex* work,
                                                int lwork, int* info, aclsolverGesvdjInfo_t params, int batchSize);

    /** Query workspace in aclFloatComplex elements. A is a column-major Device matrix.
     *  m<=4096 and n<=8192; exceeding makes this query return INVALID_VALUE (the
     *  query writes no status buffer; the execute entry writes devInfo=-1/-2). */
    aclsolverStatus_t aclsolverCgetrf_bufferSize(aclsolverHandle_t handle, int m, int n, aclFloatComplex* A, int lda,
                                                 int* Lwork);

    /** In-place LU with deterministic partial pivoting. Null devIpiv selects no pivoting.
     * A, Workspace, devIpiv and devInfo are Device pointers; lda >= max(1, m).
     * devInfo is 0, the first zero diagonal (1-based), or a negative argument index excluding handle.
      m<=4096 and n<=8192;
     * exceeding returns INVALID_VALUE with devInfo=-1 (m) / -2 (n). */
    aclsolverStatus_t aclsolverCgetrf(aclsolverHandle_t handle, int m, int n, aclFloatComplex* A, int lda,
                                      aclFloatComplex* Workspace, int* devIpiv, int* devInfo);

    /** Query inverse workspace in aclFloatComplex elements. n<=4096; exceeding
     *  makes this query return INVALID_VALUE (the query writes no status buffer;
     *  the execute entry writes devInfo=-1). */
    aclsolverStatus_t aclsolverCgetri_bufferSize(aclsolverHandle_t handle, int n, aclFloatComplex* A, int lda,
                                                 int* Lwork);

    /** In-place inverse from column-major LU and 1-based pivots; null pivots denote no pivoting.
     * All buffers are Device pointers. Workspace must not overlap A.
      n<=4096, exceeding returns INVALID_VALUE
     * with devInfo=-1. */
    aclsolverStatus_t aclsolverCgetri(aclsolverHandle_t handle, int n, aclFloatComplex* A, int lda, int* devIpiv,
                                      aclFloatComplex* Workspace, int Lwork, int* devInfo);

    /** Out-of-place inverse from column-major LU factors.
     * Aarray and Carray are Device arrays of Device pointers; every input and output
     * matrix uses its respective leading dimension (lda/ldc) and all output matrices
     * must be mutually disjoint and non-overlapping with the inputs. n is in [0, 4096],
     * batchSize is in [0, 1000000], and lda/ldc >= max(1, n); invalid scalar arguments
     * return INVALID_VALUE. PivotArray contains n * batchSize contiguous 1-based pivots,
     * or is null when every input is an unpivoted LU factor. infoArray is a Device int32
     * array with one status per batch: 0 for success, a positive first zero-pivot index,
     * or a negative invalid-argument index (excluding handle). A zero-order non-empty
     * batch requires only a valid Device infoArray of batchSize integers, which is cleared
     * to zero; Aarray, PivotArray and Carray may then be null and are not accessed.
     * When n exceeds 4096 with a valid batchSize, the negative argument code fills all
     * batchSize slots; an invalid batchSize itself reports only infoArray[0]. A zero-size
     * batch returns success after scalar validation. */
    aclsolverStatus_t aclsolverCgetriBatched(aclsolverHandle_t handle, int n, const aclFloatComplex* const Aarray[],
                                             int lda, const int* PivotArray, aclFloatComplex* const Carray[], int ldc,
                                             int* infoArray, int batchSize);

    /** Direct out-of-place inverse of original column-major matrices, 0 <= n <= 32.
     * A and Ainv are Device arrays of Device pointers. Each batch writes its own Device info.
     * Invalid dimensions return INVALID_VALUE. n > 32 never forwards to CgetriBatched.
     */
    aclsolverStatus_t aclsolverCmatinvBatched(aclsolverHandle_t handle, int n, const aclFloatComplex* const A[],
                                              int lda, aclFloatComplex* const Ainv[], int lda_inv, int* info,
                                              int batchSize);

#ifdef __cplusplus
}

/**
 * @brief Cholesky factorization of a single real float symmetric positive-definite matrix
 *
 * @param handle aclsolver handle created by aclsolverCreate
 * @param uplo 'L' computes the lower triangular factor (A = L * L^T), 'U' the upper factor
 * @param m rows of matrix A; must equal n (Cholesky requires a square n-by-n matrix)
 * @param n matrix order, valid range [1, 8192]
 * @param A input/output matrix, FLOAT32, n * n layout with column stride lda; holds the
 *          factor in the selected triangle on return
 * @param lda leading dimension, lda >= n and lda <= 16384 (the kernel stores the row
 *            gap of DataCopyExtParams in a uint16_t byte counter; with the 'U' factor
 *            the member column count shrinks per iteration, so the worst-case gap is
 *            bounded by lda itself, not by lda - n)
 * @param info result info pointer; must be a valid pointer (not dereferenced in the
 *             current version, reserved for future use)
 * @return aclError ACL_SUCCESS on success, ACL_ERROR_INVALID_PARAM on invalid input
 */
aclError aclsolverSpotrf(aclsolverHandle_t handle, const char uplo, const int64_t m, const int64_t n, float* A,
                         const int64_t lda, int32_t* info);

/**
 * @brief Compute eigenvalues and optionally eigenvectors of a complex Hermitian matrix.
 *
 * A uses column-major storage. W returns eigenvalues in ascending order. When jobz is
 * ACLSOLVER_EIG_MODE_VECTOR, A is overwritten by column-major eigenvectors. On a
 * numerically successful solve (*info == 0), those columns form an orthonormal matrix
 * (V^H V = I): each column has unit 2-norm and distinct columns have zero inner product.
 *
 * A, W and info are HOST buffers: the call stages A to Device internally, runs the
 * selected path (device kernels or the documented host fallback), synchronizes, and
 * writes the eigenvalues to W, the eigenvectors back into A (vector mode) and the
 * status to info before returning. This differs from the Ascend 950 C APIs above,
 * which take Device buffers directly.
 *
 * @param handle Solver handle created by aclsolverCreate.
 * @param jobz ACLSOLVER_EIG_MODE_NOVECTOR or ACLSOLVER_EIG_MODE_VECTOR; the character
 *             forms 'N' and 'V' cast to the enum are accepted as well.
 * @param uplo ACLSOLVER_FILL_MODE_LOWER or ACLSOLVER_FILL_MODE_UPPER; the character
 *             forms 'L' and 'U' cast to the enum are accepted as well.
 * @param n Non-negative order of the matrix. n = 0 returns ACL_SUCCESS with info = 0
 *          without accessing A or W. The practical size is constrained by available
 *          host and device memory.
 * @param A Input Hermitian matrix in column-major storage. In vector mode, overwritten
 *          with the eigenvectors stored by column.
 * @param lda Leading dimension of A; must be at least max(1, n).
 * @param W Output array of n real eigenvalues in ascending order.
 * @param info Output status: 0 on success; negative for an invalid argument (-2 jobz,
 *             -3 uplo, -4 n, -5 A, -6 lda, -7 W); -9 host fallback exceeds the host
 *             memory budget, -10 host allocation failed, -11 unexpected host failure
 *             (-8 is reserved for the kernel-side "workspace not allocated" marker);
 *             and positive for a numerical failure.
 * @return ACL_SUCCESS on a completed call, otherwise an ACL error code.
 */
aclError aclsolverCheevj(aclsolverHandle_t handle, aclsolverEigMode_t jobz, aclsolverFillMode_t uplo, const int64_t n,
                         std::complex<float>* A, const int64_t lda, float* W, int32_t* info);
#endif

/* aclsolverSgetrs / aclsolverCgetrs 参数均为 C 兼容类型，按 C ABI 导出（issue #301：
 * 此前声明位于 extern "C" 块之外，C 消费者链接时得到 C++ mangled 符号导致 undefined reference） */
#ifdef __cplusplus
extern "C"
{
#endif

    /**
     * @brief Solve a real system of linear equations using LU factors from aclsolverSgetrf.
     *
     * Unlike the other dense real solver C APIs above, A, ipiv, B and info are HOST
     * buffers: the call stages them to Device internally, runs the triangular solves
     * on AI Core, synchronizes, and overwrites B with the solution X before returning.
     *
     * @param handle Solver handle used to select the stream for the staged work.
     * @param trans 0 solves A * X = B, 1 solves A^T * X = B; other values are rejected.
     * @param n Order of the factored matrix, 1 <= n <= 8192.
     * @param nrhs Number of right-hand-side columns, 1 <= nrhs <= 8192.
     * @param A Host buffer with the packed LU factors; at least lda * n floats.
     * @param lda Leading dimension of A; lda >= n and lda - n <= 16383.
     * @param ipiv Host buffer with the 1-based row-interchange sequence as returned by
     *             aclsolverSgetrf; every entry must lie in [1, n], otherwise the call
     *             is rejected before any Device work with info set to -4.
     * @param B Host buffer with the right-hand sides; overwritten with the solution X;
     *          row-major; at least n * ldb floats.
     * @param ldb Leading dimension of B; ldb >= nrhs and ldb - nrhs <= 16383.
     * @param info Host output; set to 0 once the call completes successfully, set to -4
     *             when an ipiv entry is outside [1, n], and left unmodified when the
     *             call is rejected for other invalid arguments.
     * @return ACL_SUCCESS on success, ACL_ERROR_INVALID_PARAM for invalid arguments, or
     *         ACL_ERROR_RT_FEATURE_NOT_SUPPORT if no AI cores are available. Stream queries and
     *         runtime operations such as allocation, copies and synchronization propagate their errors.
     */
    aclError aclsolverSgetrs(aclsolverHandle_t handle, const uint64_t trans, const int64_t n, const int64_t nrhs,
                             float* A, const int64_t lda, int32_t* ipiv, float* B, const int64_t ldb, int32_t* info);

    /**
     * @brief Solve a complex system of linear equations using LU factors from aclsolverCgetrf.
     *
     * A, ipiv, B and info are HOST buffers, staged to Device internally and written
     * back before returning, exactly like aclsolverSgetrs; B is overwritten with X.
     * A and B use the C-compatible aclFloatComplex type (two consecutive IEEE float32,
     * layout-identical to std::complex<float>), so C consumers can call this entry
     * without reinterpret_cast.
     *
     * @param handle Solver handle used to select the stream for the staged work.
     * @param trans 0 solves A * X = B, 1 solves A^T * X = B, 2 solves A^H * X = B;
     *              other values are rejected.
     * @param n Order of the factored matrix, 1 <= n <= 8192.
     * @param nrhs Number of right-hand-side columns, 1 <= nrhs <= 8192.
     * @param A Host buffer with the packed LU factors; at least lda * n complex elements.
     * @param lda Leading dimension of A; lda >= n and lda - n <= 8191.
     * @param ipiv Host buffer with the 1-based row-interchange sequence as returned by
     *             aclsolverCgetrf; every entry must lie in [1, n], otherwise the call
     *             is rejected before any Device work with info set to -4.
     * @param B Host buffer with the right-hand sides; overwritten with the solution X;
     *          row-major; at least n * ldb complex elements.
     * @param ldb Leading dimension of B; ldb >= nrhs, ldb - nrhs <= 8191, and
     *            ldb - nrhs <= 4095 when nrhs > 4096.
     * @param info Host output; set to 0 once the call completes successfully, set to -4
     *             when an ipiv entry is outside [1, n], and left unmodified when the
     *             call is rejected for other invalid arguments.
     * @return ACL_SUCCESS on success, ACL_ERROR_INVALID_PARAM for invalid arguments, or
     *         ACL_ERROR_RT_FEATURE_NOT_SUPPORT if no AI cores are available. Stream queries and
     *         runtime operations such as allocation, copies and synchronization propagate their errors.
     */
    aclError aclsolverCgetrs(aclsolverHandle_t handle, const uint64_t trans, const int64_t n, const int64_t nrhs,
                             aclFloatComplex* A, const int64_t lda, int32_t* ipiv, aclFloatComplex* B,
                             const int64_t ldb, int32_t* info);

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
/**
 * @brief Cholesky factorization of a single complex Hermitian positive-definite matrix (A = L * L^H or U^H * U)
 *
 * @param handle aclsolver handle created by aclsolverCreate
 * @param uplo selects which triangular part of A is stored and where the factor is written:
 *             'U' for upper triangular (factorization A = U^H * U),
 *             'L' for lower triangular (factorization A = L * L^H).
 *             Both 'U' and 'L' are supported; only the uppercase forms are accepted, other
 *             values are rejected with ACL_ERROR_INVALID_PARAM. The factor is written into
 *             the triangular part selected by uplo (if uplo='U' the upper triangle contains U;
 *             if uplo='L' the lower triangle contains L).
 * @param n order of matrix A, valid range [1, 8192]
 * @param A input/output matrix, complex float (std::complex<float>), row-major with leading
 *          dimension lda; on return, contains the factor U (if uplo='U') or L (if uplo='L') in the
 *          specified triangular part; the other triangular part is unchanged.
 * @param lda Leading dimension of A; must be at least max(1, n) and at most 16384.
 * @param info Host output; written as 0 on successful return (non-positive definiteness
 *             is not detected), and left unmodified on failure paths; must be a valid
 *             non-null pointer
 * @return aclError ACL_SUCCESS on success, ACL_ERROR_INVALID_PARAM on invalid input
 */
aclError aclsolverCpotrf(aclsolverHandle_t handle, const char uplo, const int64_t n, std::complex<float>* A,
                         const int64_t lda, int32_t* info);

/**
 * @brief QR decomposition of a single complex matrix (A = Q * R)
 *
 * @param handle aclsolver handle created by aclsolverCreate
 * @param m rows of matrix A, must be positive
 * @param n columns of matrix A, must be positive
 * @param A input/output matrix, complex float (std::complex<float>), m * n layout with
 *          column stride lda; on return, contains the upper triangular matrix R and the
 *          elementary reflectors used to construct Q (see tau)
 * @param lda leading dimension; must be at least max(1, m).
 * @param tau output scalar factors of the elementary reflectors (length min(m, n))
 * @param info result info; not written in current version
 * @return aclError ACL_SUCCESS on success, ACL_ERROR_INVALID_PARAM on invalid input
 */
aclError aclsolverCgeqrf(aclsolverHandle_t handle, const int64_t m, const int64_t n, std::complex<float>* A,
                         const int64_t lda, std::complex<float>* tau, int32_t* info);
#endif
