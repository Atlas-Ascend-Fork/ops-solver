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
 * \file cann_ops_solver_common.h
 * \brief aclsolver common types and status codes.
 */

#pragma once

#ifdef __cplusplus
#include <acl/acl.h>
#else
#include <acl/acl_rt.h>
#endif
#include <stddef.h>

#ifdef __cplusplus
#include <complex>
#include <type_traits>
#endif

#ifdef __cplusplus
extern "C"
{
#endif

    /*! \brief aclsolver status codes definition */
    typedef enum aclsolverStatus
    {
        ACLSOLVER_STATUS_SUCCESS = 0,           /**< Function succeeds */
        ACLSOLVER_STATUS_NOT_INITIALIZED = 1,   /**< aclsolver library not initialized */
        ACLSOLVER_STATUS_ALLOC_FAILED = 2,      /**< resource allocation failed */
        ACLSOLVER_STATUS_INVALID_VALUE = 3,     /**< invalid argument value or pointer was passed to function */
        ACLSOLVER_STATUS_MAPPING_ERROR = 4,     /**< access to memory space failed */
        ACLSOLVER_STATUS_EXECUTION_FAILED = 5,  /**< program failed to execute */
        ACLSOLVER_STATUS_INTERNAL_ERROR = 6,    /**< an internal aclsolver operation failed */
        ACLSOLVER_STATUS_NOT_SUPPORTED = 7,     /**< function or requested input configuration is not supported */
        ACLSOLVER_STATUS_ARCH_MISMATCH = 8,     /**< architecture mismatch */
        ACLSOLVER_STATUS_HANDLE_IS_NULLPTR = 9, /**< aclsolver handle is null pointer */
        ACLSOLVER_STATUS_INVALID_ENUM = 10,     /**< unsupported enum value was passed to function */
        ACLSOLVER_STATUS_UNKNOWN = 11,          /**< back-end returned an unsupported status code */
        ACLSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED = 12, /**< missing IRS parameter object */
        ACLSOLVER_STATUS_IRS_PARAMS_INVALID = 13,         /**< invalid IRS parameter setting */
        ACLSOLVER_STATUS_IRS_OUT_OF_RANGE = 14, /**< numerical failure of iterative refinement, reported by niter */
        ACLSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED = 15, /**< missing IRS result object */
    } aclsolverStatus_t;

    typedef void* aclsolverHandle_t;
    /*! \brief Opaque Host parameters and convergence results for Jacobi SVD. */
    typedef struct aclsolverGesvdjInfo* aclsolverGesvdjInfo_t;

    /*! \brief Opaque Host parameters and convergence results for Jacobi eigensolvers. */
    typedef struct aclsolverSyevjInfo* aclsolverSyevjInfo_t;

    /*! \brief Two consecutive FP32 components, matching std::complex<float> storage.
     * Device buffers may be reused by C and C++ APIs; host objects must not be accessed
     * through an unrelated type. Copy host values or initialize components explicitly.
     */
    typedef struct
    {
        float real;
        float imag;
    } aclsolverFloatComplex;

    /*! Complex64 ABI: two consecutive IEEE float32 values, compatible with cuComplex. */
    typedef struct
    {
        float real;
        float imag;
    } aclFloatComplex;

    /*! \brief Triangle used by Hermitian solver routines. */
    typedef enum
    {
        ACLSOLVER_FILL_MODE_LOWER = 0,
        ACLSOLVER_FILL_MODE_UPPER = 1
    } aclsolverFillMode_t;

    /*! \brief Diagonal storage of a triangular matrix. */
    typedef enum
    {
        ACLSOLVER_DIAG_NON_UNIT = 0, /**< Read the diagonal entries from the matrix. */
        ACLSOLVER_DIAG_UNIT = 1      /**< Assume ones without accessing the stored diagonal. */
    } aclsolverDiagType_t;

    /*! \brief Opaque parameter object. Passing nullptr selects the default parameters.
     *
     * Aligned with cusolverDnParams_t. An implementation that needs an explicit object
     * must also ship aclsolverDnCreateParams / aclsolverDnDestroyParams.
     */
    typedef void* aclsolverParams_t;

    /*! \brief Opaque Host configuration for iterative refinement. */
    typedef struct aclsolverDnIRSParams* aclsolverDnIRSParams_t;

    /*! \brief Opaque Host result object for iterative refinement. */
    typedef struct aclsolverDnIRSInfos* aclsolverDnIRSInfos_t;

    /*! \brief IRS solver precisions. Floating-point values match cusolverPrecType_t. */
    typedef enum
    {
        ACLSOLVER_PREC_NOT_SET = 0, /**< Initial state of a newly created IRS parameter object. */
        ACLSOLVER_PREC_R_64F = 1203,
        ACLSOLVER_PREC_R_32F = 1204,
        ACLSOLVER_PREC_R_16F = 1205,
        ACLSOLVER_PREC_R_16BF = 1206,
        ACLSOLVER_PREC_R_TF32 = 1207,
        ACLSOLVER_PREC_C_64F = 1213,
        ACLSOLVER_PREC_C_32F = 1214,
        ACLSOLVER_PREC_C_16F = 1215,
        ACLSOLVER_PREC_C_16BF = 1216,
        ACLSOLVER_PREC_C_TF32 = 1217
    } aclsolverPrecType_t;

    /*! \brief Iterative refinement strategies, aligned with cusolverIRSRefinement_t. */
    typedef enum
    {
        ACLSOLVER_IRS_REFINE_NOT_SET = 1100,         /**< No strategy selected yet. */
        ACLSOLVER_IRS_REFINE_NONE = 1101,            /**< Solve without refinement. */
        ACLSOLVER_IRS_REFINE_CLASSICAL = 1102,       /**< Classical refinement. */
        ACLSOLVER_IRS_REFINE_CLASSICAL_GMRES = 1103, /**< Classical refinement with inner GMRES. */
        ACLSOLVER_IRS_REFINE_GMRES = 1104,           /**< GMRES refinement. */
        ACLSOLVER_IRS_REFINE_GMRES_GMRES = 1105,     /**< GMRES with inner GMRES. */
        ACLSOLVER_IRS_REFINE_GMRES_NOPCOND = 1106    /**< Unpreconditioned GMRES. */
    } aclsolverIRSRefinement_t;

    /*! \brief Operation applied to a matrix operand, aligned with cublasOperation_t */
    typedef enum
    {
        ACLSOLVER_OP_N = 0, /**< no transpose */
        ACLSOLVER_OP_T = 1, /**< transpose */
        ACLSOLVER_OP_C = 2  /**< conjugate transpose */
    } aclsolverOperation_t;

    /*! \brief Side from which an orthogonal factor is applied, aligned with cublasSideMode_t */
    typedef enum
    {
        ACLSOLVER_SIDE_LEFT = 0, /**< aligned with CUBLAS_SIDE_LEFT */
        ACLSOLVER_SIDE_RIGHT = 1 /**< aligned with CUBLAS_SIDE_RIGHT */
    } aclsolverSideMode_t;

    /*! \brief Direction in which the elementary reflectors are stored */
    typedef enum
    {
        ACLSOLVER_DIRECT_FORWARD = 0, /**< aligned with CUBLAS_DIRECT_FORWARD */
        ACLSOLVER_DIRECT_BACKWARD = 1 /**< aligned with CUBLAS_DIRECT_BACKWARD */
    } aclsolverDirectMode_t;

    /*! \brief Storage layout of the reflector vectors */
    typedef enum
    {
        ACLSOLVER_STOREV_COLUMNWISE = 0 /**< aligned with CUBLAS_STOREV_COLUMNWISE */
    } aclsolverStorevMode_t;

    /*! \brief Element data type of a generic (X-prefixed) interface */
    typedef enum
    {
        ACLSOLVER_R_32F = 0, /**< aligned with CUDA_R_32F */
        ACLSOLVER_C_32F = 1, /**< aligned with CUDA_C_32F */
        ACLSOLVER_R_64F = 2, /**< Real double precision */
        ACLSOLVER_C_64F = 3  /**< Complex double precision */
    } aclsolverDataType_t;

    /*! \brief Library property type queried by aclsolverGetProperty, aligned with CUDA libraryPropertyType */
    typedef enum
    {
        ACLSOLVER_MAJOR_VERSION = 0, /**< major version number, aligned with CUDA MAJOR_VERSION */
        ACLSOLVER_MINOR_VERSION = 1, /**< minor version number, aligned with CUDA MINOR_VERSION */
        ACLSOLVER_PATCH_LEVEL = 2    /**< patch level version number, aligned with CUDA PATCH_LEVEL */
    } aclsolverLibraryPropertyType_t;

    /*! \brief Algorithm selected for a generic (X-prefixed) interface.
     * The routines that support each value are listed with aclsolverDnSetAdvOptions.
     */
    typedef enum
    {
        ACLSOLVER_ALG_0 = 0, /**< default algorithm */
        ACLSOLVER_ALG_1 = 1, /**< alternate algorithm */
        ACLSOLVER_ALG_2 = 2  /**< alternate algorithm */
    } aclsolverAlgMode_t;

    /*! \brief Deterministic result mode of a solver handle. */
    typedef enum
    {
        ACLSOLVER_DETERMINISTIC_RESULTS = 1,          /**< Compute bitwise deterministic results (default). */
        ACLSOLVER_ALLOW_NON_DETERMINISTIC_RESULTS = 2 /**< Allow non-deterministic results. */
    } aclsolverDeterministicMode_t;

    /*! \brief Routine configured through aclsolverDnSetAdvOptions */
    typedef enum
    {
        ACLSOLVER_FUNC_GETRF = 0,       /**< LU factorization */
        ACLSOLVER_FUNC_POTRF = 1,       /**< Cholesky factorization */
        ACLSOLVER_FUNC_SYEVBATCHED = 2, /**< batched symmetric eigendecomposition */
        ACLSOLVER_FUNC_GEQRF = 3,       /**< QR factorization */
        ACLSOLVER_FUNC_SYEVD = 4,       /**< symmetric eigendecomposition */
        ACLSOLVER_FUNC_GESVD = 5,       /**< singular value decomposition */
        ACLSOLVER_FUNC_GEEV = 6         /**< nonsymmetric eigendecomposition */
    } aclsolverFunction_t;

    /*! \brief Logging level */
    typedef enum
    {
        ACLSOLVER_LOG_LEVEL_OFF = 0,      /**< logging is disabled (default) */
        ACLSOLVER_LOG_LEVEL_ERROR = 1,    /**< only errors are logged */
        ACLSOLVER_LOG_LEVEL_TRACE = 2,    /**< kernel-launching calls log their parameters */
        ACLSOLVER_LOG_LEVEL_HINTS = 3,    /**< performance hints */
        ACLSOLVER_LOG_LEVEL_INFO = 4,     /**< general information about the library execution */
        ACLSOLVER_LOG_LEVEL_API_TRACE = 5 /**< API calls log their parameters */
    } aclsolverLogLevel_t;

    /*! \brief Logging mask bits; combine with bitwise or */
    typedef enum
    {
        ACLSOLVER_LOG_MASK_OFF = 0,
        ACLSOLVER_LOG_MASK_ERROR = 1,
        ACLSOLVER_LOG_MASK_TRACE = 2,
        ACLSOLVER_LOG_MASK_HINTS = 4,
        ACLSOLVER_LOG_MASK_INFO = 8,
        ACLSOLVER_LOG_MASK_API_TRACE = 16
    } aclsolverLogMask_t;

    /*! \brief Logging callback */
    typedef void (*aclsolverLoggerCallback_t)(int logLevel, const char* functionName, const char* message);

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
static_assert(sizeof(aclsolverFloatComplex) == 2 * sizeof(float), "complex size must be two FP32 components");
static_assert(alignof(aclsolverFloatComplex) == alignof(float), "complex alignment must match FP32");
static_assert(offsetof(aclsolverFloatComplex, real) == 0, "real must be the first component");
static_assert(offsetof(aclsolverFloatComplex, imag) == sizeof(float), "imag must follow real");
static_assert(sizeof(aclsolverFloatComplex) == sizeof(std::complex<float>) &&
                  alignof(aclsolverFloatComplex) == alignof(std::complex<float>),
              "C and C++ complex storage must have identical size and alignment");
static_assert(std::is_standard_layout<aclsolverFloatComplex>::value &&
                  std::is_trivially_copyable<aclsolverFloatComplex>::value,
              "complex values must remain standard layout and trivially copyable");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(aclsolverFloatComplex) == 2 * sizeof(float), "complex size must be two FP32 components");
_Static_assert(_Alignof(aclsolverFloatComplex) == _Alignof(float), "complex alignment must match FP32");
_Static_assert(offsetof(aclsolverFloatComplex, real) == 0, "real must be the first component");
_Static_assert(offsetof(aclsolverFloatComplex, imag) == sizeof(float), "imag must follow real");
#endif
