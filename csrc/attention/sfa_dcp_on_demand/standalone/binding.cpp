// SPDX-License-Identifier: Apache-2.0
#include <ATen/core/Tensor.h>
#include <torch/library.h>
#include <acl/acl.h>
#include <acl/acl_rt.h>
#include <torch_npu/csrc/aten/CustomFunctions.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <cstdint>
#include <cstring>

#ifdef DCP8_BUILD_PACK
extern "C" void launch_dcp8_pack(void* stream, void* main, void* rope, void* slots, void* wire,
                                 uint64_t mainPitch, uint64_t ropePitch, uint64_t rows, uint32_t pageShift,
                                 uint32_t live, uint32_t capacity, uint32_t aiv);
#endif
#ifdef DCP8_BUILD_SCATTER
extern "C" void launch_dcp8_restore(void* stream, void* wire, void* slots, void* main, void* rope,
                                    uint32_t capacity, uint32_t rows, uint32_t aiv);
#endif
#ifdef DCP8_BUILD_MARK
extern "C" void launch_dcp8_mark(void* stream, void* tokens, void* requests, void* visible, void* table,
                                 void* scratch, uint32_t rows, uint32_t width, uint32_t pitch,
                                 uint32_t requestCount, uint32_t cols, uint64_t tablePitch,
                                 uint32_t pages, uint32_t aiv);
#endif

namespace {
uint32_t vector_cores(int device)
{
    const char* soc = aclrtGetSocName();
    TORCH_CHECK(soc != nullptr && std::strcmp(soc, DCP8_EXPECTED_SOC) == 0,
                "dcp8_fused compiled for ", DCP8_EXPECTED_SOC, ", got ", soc ? soc : "<unknown>");
    int64_t cores = 0;
    TORCH_CHECK(aclGetDeviceCapability(device, ACL_DEVICE_INFO_VECTOR_CORE_NUM, &cores) == ACL_SUCCESS &&
                    cores > 0 && cores <= UINT32_MAX,
                "Could not read vector core count for device ", device);
    return static_cast<uint32_t>(cores);
}

#ifdef DCP8_BUILD_PACK
void pack(const at::Tensor& main, const at::Tensor& rope, const at::Tensor& slots, int64_t count, at::Tensor& wire)
{
    const auto device = main.device();
    TORCH_CHECK(device.type() == c10::DeviceType::PrivateUse1 && slots.device() == device &&
                    rope.device() == device && wire.device() == device, "All tensors must be on the same NPU");
    TORCH_CHECK(main.scalar_type() == at::kBFloat16 && rope.scalar_type() == at::kBFloat16 &&
                    main.dim() == 4 && rope.dim() == 4 && main.size(0) > 0 && main.size(1) > 0 &&
                    main.size(0) == rope.size(0) && main.size(1) == rope.size(1) && main.size(2) == 1 &&
                    rope.size(2) == 1 && main.size(3) == 512 && rope.size(3) == 64,
                "Expected BF16 caches [pages, P, 1, 512] and [pages, P, 1, 64]");
    const int64_t block = main.size(1);
    TORCH_CHECK(block <= INT32_MAX && (block & (block - 1)) == 0, "Expected power-of-two page size");
    TORCH_CHECK(slots.scalar_type() == at::kLong && slots.dim() == 1 && slots.is_contiguous() &&
                    slots.numel() > 0 && slots.numel() <= INT32_MAX && count >= 0 && count <= slots.numel(),
                "Expected int64 physical slots [R] and a valid live count");
    TORCH_CHECK(wire.scalar_type() == at::kBFloat16 && wire.dim() == 3 && wire.size(0) == slots.numel() &&
                    wire.size(1) == 1 && wire.size(2) == 576 && wire.is_contiguous(),
                "Expected contiguous BF16 wire [R, 1, 576]");
    TORCH_CHECK(!wire.is_alias_of(main) && !wire.is_alias_of(rope) && !wire.is_alias_of(slots),
                "Pack output must have separate storage");
    const c10_npu::OptionalNPUGuard guard(device);
    for (const at::Tensor* t : {&main, &rope}) {
        const auto format = at_npu::native::custom_ops::get_npu_format(*t);
        TORCH_CHECK(format == ACL_FORMAT_ND || (format == ACL_FORMAT_NCHW && t->is_contiguous()),
                    "Expected ND cache views or contiguous NCHW storage");
        TORCH_CHECK(t->stride(3) == 1 && t->stride(1) == t->size(3) &&
                        t->stride(0) >= block * t->size(3) && t->stride(0) % 16 == 0,
                    "Pack needs dense rows and a 32-byte-aligned page pitch");
    }
    TORCH_CHECK(at_npu::native::custom_ops::get_npu_format(slots) == ACL_FORMAT_ND &&
                    at_npu::native::custom_ops::get_npu_format(wire) == ACL_FORMAT_ND,
                "Expected ND slots and wire");
    void* srcMain = main.data_ptr();
    void* srcRope = rope.data_ptr();
    void* idx = slots.data_ptr();
    void* dst = wire.data_ptr();
    TORCH_CHECK(((reinterpret_cast<uintptr_t>(srcMain) | reinterpret_cast<uintptr_t>(srcRope) |
                  reinterpret_cast<uintptr_t>(dst)) & 31) == 0, "Payload tensors must be 32-byte aligned");
    static const uint32_t aiv = vector_cores(device.index());
    const auto stream = c10_npu::getCurrentNPUStream().stream();
    const uint64_t mainPitch = main.stride(0);
    const uint64_t ropePitch = rope.stride(0);
    const uint64_t rows = main.numel() / 512;
    const uint32_t pageShift = __builtin_ctz(static_cast<uint32_t>(block));
    const uint32_t live = static_cast<uint32_t>(count);
    const uint32_t capacity = static_cast<uint32_t>(wire.size(0));
    at_npu::native::OpCommand command;
    command.Name("Dcp8PackBf16");
    command.SetCustomHandler([=]() -> int {
        launch_dcp8_pack(stream, srcMain, srcRope, idx, dst, mainPitch, ropePitch, rows, pageShift, live, capacity, aiv);
        return 0;
    });
    command.Run();
}
#endif

#ifdef DCP8_BUILD_SCATTER
void scatter(const at::Tensor& wire, const at::Tensor& slots, at::Tensor& main, at::Tensor& rope)
{
    const auto device = wire.device();
    TORCH_CHECK(device.type() == c10::DeviceType::PrivateUse1 && slots.device() == device &&
                    main.device() == device && rope.device() == device,
                "All tensors must be on the same NPU");
    TORCH_CHECK(wire.scalar_type() == at::kBFloat16 && wire.dim() == 3 && wire.size(0) > 0 &&
                    wire.size(0) % 8 == 0 && wire.size(1) == 1 && wire.size(2) == 576,
                "Expected field-major BF16 wire [8*R, 1, 576]");
    TORCH_CHECK(slots.scalar_type() == at::kInt && slots.dim() == 1 && slots.numel() == wire.size(0),
                "Expected int32 global slots [8*R]");
    TORCH_CHECK(main.scalar_type() == at::kBFloat16 && rope.scalar_type() == at::kBFloat16 &&
                    main.dim() == 4 && rope.dim() == 4 && main.size(0) > 0 && main.size(1) > 0 &&
                    main.size(0) == rope.size(0) && main.size(1) == rope.size(1) && main.size(2) == 1 &&
                    rope.size(2) == 1 && main.size(3) == 512 && rope.size(3) == 64,
                "Expected BF16 PA outputs [pages, P, 1, 512] and [pages, P, 1, 64]");
    const int64_t nrows = main.numel() / 512;
    TORCH_CHECK(nrows <= INT32_MAX && wire.size(0) <= nrows, "Invalid DCP8 sizes or int32 slot range");
    TORCH_CHECK(wire.is_contiguous() && slots.is_contiguous() && main.is_contiguous() && rope.is_contiguous(),
                "DCP8 wire, slots and outputs must be contiguous");
    TORCH_CHECK(!main.is_alias_of(rope) && !main.is_alias_of(wire) && !main.is_alias_of(slots) &&
                    !rope.is_alias_of(wire) && !rope.is_alias_of(slots), "Outputs must have separate storage");
    const c10_npu::OptionalNPUGuard guard(device);
    // Logical contiguity alone does not exclude internal blocked/NZ storage.
    for (const at::Tensor* t : {&wire, &slots, static_cast<const at::Tensor*>(&main),
                                static_cast<const at::Tensor*>(&rope)}) {
        const auto format = at_npu::native::custom_ops::get_npu_format(*t);
        TORCH_CHECK(format == ACL_FORMAT_ND, "DCP8 fused scatter requires ND physical storage, got ", format);
    }
    // One device per torchrun process, all eight ranks on identical A3 chips.
    static const uint32_t aiv = vector_cores(device.index());
    const auto stream = c10_npu::getCurrentNPUStream().stream();
    const uint32_t capacity = static_cast<uint32_t>(wire.size(0) / 8);
    const uint32_t rows = static_cast<uint32_t>(nrows);
    void* src = wire.data_ptr();
    void* idx = slots.data_ptr();
    void* dst = main.data_ptr();
    void* pos = rope.data_ptr();
    TORCH_CHECK(((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst) |
                  reinterpret_cast<uintptr_t>(pos)) & 31) == 0, "Payload tensors must be 32-byte aligned");
    at_npu::native::OpCommand command;
    command.Name("Dcp8RestoreBf16");
    command.SetCustomHandler([stream, src, idx, dst, pos, capacity, rows]() -> int {
        launch_dcp8_restore(stream, src, idx, dst, pos, capacity, rows, aiv);
        return 0;
    });
    command.Run();
}
#endif

#ifdef DCP8_BUILD_MARK
void mark(const at::Tensor& tokens, const at::Tensor& requests, const at::Tensor& visible,
          const at::Tensor& table, at::Tensor& scratch)
{
    const auto device = tokens.device();
    TORCH_CHECK(device.type() == c10::DeviceType::PrivateUse1, "Expected NPU TopK");
    const c10_npu::OptionalNPUGuard guard(device);
    for (const at::Tensor* t : {&tokens, &requests, &visible, &table, static_cast<const at::Tensor*>(&scratch)}) {
        TORCH_CHECK(t->device() == device && t->scalar_type() == at::kInt &&
                        at_npu::native::custom_ops::get_npu_format(*t) == ACL_FORMAT_ND,
                    "DCP8 marker requires INT32 ND tensors on the same NPU");
        TORCH_CHECK(t == &scratch || !scratch.is_alias_of(*t), "Scratch must have separate storage");
    }
    TORCH_CHECK((tokens.dim() == 2 || (tokens.dim() == 3 && tokens.size(1) == 1)) &&
                    tokens.size(0) <= INT32_MAX && tokens.size(-1) > 0 && tokens.size(-1) <= 4096 &&
                    tokens.stride(-1) == 1 && tokens.stride(0) >= tokens.size(-1) &&
                    tokens.stride(0) <= UINT32_MAX / 4,
                "Expected [T,K] or [T,1,K] TopK, unit column stride, K <= 4096");
    TORCH_CHECK(requests.dim() == 1 && visible.dim() == 1 && tokens.size(0) == requests.numel() &&
                    requests.numel() == visible.numel() && requests.is_contiguous() && visible.is_contiguous(),
                "Expected one contiguous request ID and visible length per row");
    TORCH_CHECK(table.dim() == 2 && table.size(0) > 0 && table.size(0) <= INT32_MAX &&
                    table.size(1) > 0 && table.size(1) <= 6144 && table.stride(1) == 1,
                "Expected [requests,1..6144] compact page table with unit column stride");
    TORCH_CHECK(scratch.dim() == 1 && scratch.is_contiguous() && scratch.numel() > 1 &&
                    scratch.numel() - 1 <= INT32_MAX && (scratch.numel() - 1) % 128 == 0 &&
                    (reinterpret_cast<uintptr_t>(scratch.data_ptr()) & 31) == 0,
                "Expected aligned scratch with whole pages of 128 and one sentinel");
    if (!tokens.size(0)) {
        return;
    }
    static const uint32_t aiv = vector_cores(device.index());
    const auto stream = c10_npu::getCurrentNPUStream().stream();
    const uint32_t rows = tokens.size(0), width = tokens.size(-1), pitch = tokens.stride(0);
    const uint32_t count = table.size(0), cols = table.size(1), pages = (scratch.numel() - 1) / 128;
    const uint64_t tablePitch = table.stride(0);
    void* src = tokens.data_ptr();
    void* req = requests.data_ptr();
    void* vis = visible.data_ptr();
    void* ids = table.data_ptr();
    void* dst = scratch.data_ptr();
    at_npu::native::OpCommand command;
    command.Name("Dcp8Mark");
    command.SetCustomHandler([=]() -> int {
        launch_dcp8_mark(stream, src, req, vis, ids, dst, rows, width, pitch, count, cols, tablePitch, pages, aiv);
        return 0;
    });
    command.Run();
}
#endif

}  // namespace

TORCH_LIBRARY(dcp8_fused, m)
{
#ifdef DCP8_BUILD_PACK
    m.def("pack_(Tensor main, Tensor rope, Tensor slots, int count, Tensor(a!) wire) -> ()");
#endif
#ifdef DCP8_BUILD_SCATTER
    m.def("scatter_(Tensor wire, Tensor slots, Tensor(a!) main, Tensor(b!) rope) -> ()");
#endif
#ifdef DCP8_BUILD_MARK
    m.def("mark_(Tensor tokens, Tensor requests, Tensor visible, Tensor table, Tensor(a!) scratch) -> ()");
#endif
}

TORCH_LIBRARY_IMPL(dcp8_fused, PrivateUse1, m)
{
#ifdef DCP8_BUILD_PACK
    m.impl("pack_", TORCH_FN(pack));
#endif
#ifdef DCP8_BUILD_SCATTER
    m.impl("scatter_", TORCH_FN(scatter));
#endif
#ifdef DCP8_BUILD_MARK
    m.impl("mark_", TORCH_FN(mark));
#endif
}
