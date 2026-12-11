# Complex QR Common Infrastructure Components

This directory retains only the infrastructure actually reused by the four operators, and does not contain the QR factorization, explicit Q generation, Q application, or least squares algorithms.

| Component | Responsibility | Users |
| --- | --- | --- |
| complex_qr.h | Internal parameter types, alignment, and device core count declarations | The four operators |
| complex_qr_host.h / arch35/complex_qr_host.cpp | Handle, stream, workspace boundaries, and error passing back; policy callbacks provided by operators | The four operators |
| arch35/complex_qr_device_helpers.h | Complex arithmetic and SIMT reduction | Cgeqrf, Cunmqr, CCgels |
| arch35/complex_qr_transfer.h | DMA reads/writes and event synchronization | The four operators |
| arch35/complex_qr_finite.h | General matrix finiteness scanning, without deciding operator parameters or error numbers | The validate kernels of the four operators |
| arch35/complex_qr_platform.cpp | Hardware core count query | Cgeqrf, Cungqr, Cunmqr, CCgels |
| arch35/complex_qr_info_kernel.cpp / complex_qr_finalize_info_kernel.cpp | General Device status write-back and reduction result conversion | The four operators |

Operator parameter checking, workspace planning, Device input validation, and execution entries are all in their respective `src/<operator>/arch35/`.
Cgeqrf owns the factorization panel and reflector generation; Cungqr owns the explicit Q initialization; Cunmqr owns reflector application, block updates, and their compensated matrix multiplication/packing; CCgels owns least squares orchestration and triangular back substitution.
When other operators need the preceding algorithms, they explicitly include the internal header files of the operator that owns the algorithm, without relaying declarations through utils.
