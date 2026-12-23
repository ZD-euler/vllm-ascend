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

extern "C" void launch_dcp8_slots(void* stream, void* mask, void* prefix, void* pages, void* local, void* dest,
                                  uint32_t owners, uint32_t rows, uint32_t rank, uint32_t capacity,
                                  uint32_t wide, uint32_t aiv, uint32_t tileRows);

namespace {
void slots(const at::Tensor& mask, const at::Tensor& prefix, const at::Tensor& ids,
           int64_t rank, at::Tensor& local, at::Tensor& dest, int64_t tileRows)
{
    const auto device = mask.device();
    TORCH_CHECK(device.type() == c10::DeviceType::PrivateUse1, "Expected NPU hit mask");
    const c10_npu::OptionalNPUGuard guard(device);
    for (const at::Tensor* t : {&mask, &prefix, &ids, static_cast<const at::Tensor*>(&local),
                                static_cast<const at::Tensor*>(&dest)}) {
        TORCH_CHECK(t->device() == device && t->is_contiguous() &&
                        at_npu::native::custom_ops::get_npu_format(*t) == ACL_FORMAT_ND,
                    "Expected contiguous ND slot tensors on the same NPU");
        TORCH_CHECK((t == &local || !local.is_alias_of(*t)) && (t == &dest || !dest.is_alias_of(*t)),
                    "Slot outputs require separate storage");
    }
    TORCH_CHECK((tileRows == 128 && mask.scalar_type() == at::kInt) ||
                    (tileRows == 2048 && mask.scalar_type() == at::kChar),
                "Expected INT32 with page counts or INT8 with 2048-row tile counts");
    TORCH_CHECK(mask.dim() == 2 && mask.numel() > 0 &&
                    mask.numel() <= INT32_MAX && mask.size(1) % 128 == 0 && rank >= 0 && rank < mask.size(0),
                "Expected whole 128-row pages per owner and a valid rank");
    TORCH_CHECK(prefix.dim() == 2 && prefix.scalar_type() == at::kInt && prefix.size(0) == mask.size(0) &&
                    prefix.size(1) == (mask.size(1) + tileRows - 1) / tileRows &&
                    ids.dim() == 1 && ids.numel() == mask.size(1) / 128 &&
                    (ids.scalar_type() == at::kInt || ids.scalar_type() == at::kLong),
                "Expected inclusive INT32 tile counts and INT32 or INT64 physical page IDs");
    TORCH_CHECK(local.dim() == 1 && local.scalar_type() == at::kLong && local.numel() > 0 &&
                    local.numel() <= mask.size(1) && dest.dim() == 1 && dest.scalar_type() == at::kInt &&
                    dest.numel() == local.numel() * mask.size(0),
                "Expected local INT64 and global INT32 slot vectors");
    const char* soc = aclrtGetSocName();
    TORCH_CHECK(soc != nullptr && std::strcmp(soc, DCP8_EXPECTED_SOC) == 0,
                "DCP8 slots compiled for ", DCP8_EXPECTED_SOC, ", got ", soc ? soc : "<unknown>");
    int64_t cores = 0;
    TORCH_CHECK(aclGetDeviceCapability(device.index(), ACL_DEVICE_INFO_VECTOR_CORE_NUM, &cores) == ACL_SUCCESS &&
                    cores > 0 && cores <= UINT32_MAX,
                "Unable to read AIV count");
    const auto stream = c10_npu::getCurrentNPUStream().stream();
    const uint32_t owners = mask.size(0), rows = mask.size(1), capacity = local.numel();
    const uint32_t wide = ids.scalar_type() == at::kLong;
    void* src = mask.data_ptr();
    void* counts = prefix.data_ptr();
    void* pages = ids.data_ptr();
    void* send = local.data_ptr();
    void* receive = dest.data_ptr();
    at_npu::native::OpCommand command;
    command.Name("Dcp8Slots");
    command.SetCustomHandler([=]() -> int {
        launch_dcp8_slots(stream, src, counts, pages, send, receive, owners, rows, rank, capacity, wide, cores,
                          tileRows);
        return 0;
    });
    command.Run();
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(dcp8_fused, m)
{
    m.def("slots_(Tensor mask, Tensor prefix, Tensor ids, int rank, Tensor(a!) local, Tensor(b!) dest, "
          "int tile_rows=128) -> ()");
}

TORCH_LIBRARY_IMPL(dcp8_fused, PrivateUse1, m)
{
    m.impl("slots_", TORCH_FN(slots));
}
