// SPDX-License-Identifier: Apache-2.0
// Stable compaction over 16 pages. Inclusive tile counts delimit disjoint
// output intervals, even when a tile ends in the middle of a DMA block.
#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t kRows = 2048;
constexpr uint32_t kPageSize = 128;
constexpr uint32_t kWords = kRows * 2;  // Two little-endian B32 words per physical slot.

template <HardEvent event>
__aicore__ inline void SyncSlots()
{
    SetFlag<event>(EVENT_ID0);
    WaitFlag<event>(EVENT_ID0);
}

class Dcp8Slots {
public:
    __aicore__ inline void Init(TPipe& pipe, __gm__ void* mask, __gm__ void* prefix,
                               __gm__ void* pages, __gm__ void* local, __gm__ void* dest,
                               uint32_t rows, uint32_t rank, uint32_t capacity, uint32_t tileRows)
    {
        mask_.SetGlobalBuffer((__gm__ int32_t*)mask);
        binary_.SetGlobalBuffer((__gm__ int8_t*)mask);
        prefix_.SetGlobalBuffer((__gm__ int32_t*)prefix);
        pages32_.SetGlobalBuffer((__gm__ int32_t*)pages);
        pages64_.SetGlobalBuffer((__gm__ int64_t*)pages);
        local_.SetGlobalBuffer((__gm__ int64_t*)local);
        dest_.SetGlobalBuffer((__gm__ int32_t*)dest);
        rows_ = rows;
        rank_ = rank;
        capacity_ = capacity;
        binaryTiles_ = tileRows == kRows;
        pipe.InitBuffer(hits_, kRows * 4);
        pipe.InitBuffer(floats_, kRows * 4);
        pipe.InitBuffer(bits_, kRows / 8);
        pipe.InitBuffer(lanes_, kRows * 4);
        pipe.InitBuffer(positions_, kRows * 4);
        pipe.InitBuffer(packed_, kRows * 4);
        pipe.InitBuffer(physical_, kRows * 8);
        pipe.InitBuffer(ids_, (kRows / kPageSize) * 8);
        pipe.InitBuffer(bases_, (kRows / kPageSize) * 8);
        pipe.InitBuffer(pairs_, kWords * 4);
        pipe.InitBuffer(wordOffsets_, kWords * 4);
        pipe.InitBuffer(pageMask_, kWords * 4);
        pipe.InitBuffer(rowMask_, kWords * 4);
        pipe.InitBuffer(doubled_, kWords * 4);
        pipe.InitBuffer(lookup_, kWords * 4);
        CreateVecIndex(lanes_.Get<int32_t>(), static_cast<int32_t>(0), kRows);
        PipeBarrier<PIPE_V>();
    }

    template <bool Wide>
    __aicore__ inline void Run(uint32_t owners)
    {
        const uint32_t tiles = (rows_ + kRows - 1) / kRows;
        // Contiguous runs of tiles distribute each owner's work across
        // the AIVs even when the core count is divisible by the DCP size.
        for (uint32_t t = GetBlockIdx(); t < owners * tiles; t += GetBlockNum()) {
            const uint32_t owner = t / tiles;
            const uint32_t row = (t % tiles) * kRows;
            const uint32_t count = rows_ - row < kRows ? rows_ - row : kRows;
            const uint32_t offset = owner * rows_ + row;
            // A partial final group occupies one entry of *this* owner.
            const uint32_t first = binaryTiles_ ? t : offset / kPageSize;
            const uint32_t last = binaryTiles_ ? t : (offset + count) / kPageSize - 1;
            const uint32_t begin = row == 0 ? 0 : prefix_.GetValue(first - 1);
            const uint32_t end = prefix_.GetValue(last);
            if (begin >= capacity_ || end <= begin || end > rows_ || end - begin > count) {
                continue;
            }
            const uint32_t live = (end < capacity_ ? end : capacity_) - begin;
            if (owner == rank_) {
                SyncSlots<HardEvent::S_MTE2>();
                const uint32_t n = count / kPageSize;
                if constexpr (Wide) {
                    const DataCopyExtParams copy{1, n * 8, 0, 0, 0};
                    const DataCopyPadExtParams<int64_t> pad{false, 0, 0, 0};
                    DataCopyPad(ids_.Get<int64_t>(), pages64_[row / kPageSize], copy, pad);
                } else {
                    const DataCopyExtParams copy{1, n * 4, 0, 0, 0};
                    const DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
                    DataCopyPad(ids_.Get<int32_t>(), pages32_[row / kPageSize], copy, pad);
                }
            }
            const bool full = end - begin == count;
            if (!full) {
                SyncSlots<HardEvent::V_MTE2>();
                if (binaryTiles_) {
                    DataCopy(hits_.Get<int8_t>(), binary_[offset], count);
                } else {
                    DataCopy(hits_.Get<int32_t>(), mask_[offset], count);
                }
            }
            SyncSlots<HardEvent::MTE3_V>();
            LocalTensor<int32_t> selected = lanes_.Get<int32_t>();
            if (!full) {
                SyncSlots<HardEvent::MTE2_V>();
                Compact(count);
                selected = packed_.Get<int32_t>();
            }
            LocalTensor<int32_t> positions = positions_.Get<int32_t>();
            Adds(positions, selected, static_cast<int32_t>(offset), live);
            SyncSlots<HardEvent::V_MTE3>();
            const DataCopyExtParams write{1, live * 4, 0, 0, 0};
            DataCopyPad(dest_[owner * capacity_ + begin], positions, write);
            if (owner == rank_) {
                MapLocal<Wide>(selected, count / kPageSize, live);
                SyncSlots<HardEvent::V_MTE3>();
                const DataCopyExtParams send{1, live * 8, 0, 0, 0};
                DataCopyPad(local_[begin], physical_.Get<int64_t>(), send);
            }
        }
    }

private:
    __aicore__ inline void Compact(uint32_t count)
    {
        // Only membership is converted. Addresses, including offsets
        // beyond 2^24, remain integer throughout.
        if (binaryTiles_) {
            Cast(floats_.Get<half>(), hits_.Get<int8_t>(), RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
            CompareScalar(bits_.Get<uint8_t>(), floats_.Get<half>(), half(0), CMPMODE::NE, count);
        } else {
            Cast(floats_.Get<float>(), hits_.Get<int32_t>(), RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
            CompareScalar(bits_.Get<uint8_t>(), floats_.Get<float>(), 0.0F, CMPMODE::NE, count);
        }
        PipeBarrier<PIPE_V>();
        GatherMaskParams params;
        params.repeatTimes = 1;
        params.src0BlockStride = 1;
        params.src0RepeatStride = 8;
        params.src1RepeatStride = 8;
        uint64_t kept = 0;
        GatherMask(packed_.Get<uint32_t>(), lanes_.Get<uint32_t>(), bits_.Get<uint32_t>(),
                   true, count, params, kept);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void InitPairs()
    {
        // Byte offsets [0,0,4,4,...] duplicate each compacted row into
        // the two words of the corresponding INT64 result.
        CreateVecIndex(pairs_.Get<int32_t>(), static_cast<int32_t>(0), kWords);
        Duplicate(pageMask_.Get<int32_t>(), static_cast<int32_t>(kRows - kPageSize), kWords);
        Duplicate(wordOffsets_.Get<int32_t>(), static_cast<int32_t>(0), kWords);
        Duplicate(rowMask_.Get<int32_t>(), static_cast<int32_t>(kPageSize - 1), kWords);
        PipeBarrier<PIPE_V>();
        ShiftRight(pairs_.Get<uint32_t>(), pairs_.Get<uint32_t>(), uint32_t(1), kWords);
        uint64_t high[2] = {0xaaaaaaaaaaaaaaaaULL, 0};
        Duplicate(wordOffsets_.Get<int32_t>(), static_cast<int32_t>(4), high, kWords / 64, 1, 8);
        Duplicate(rowMask_.Get<int32_t>(), static_cast<int32_t>(0), high, kWords / 64, 1, 8);
        PipeBarrier<PIPE_V>();
        ShiftLeft(pairs_.Get<uint32_t>(), pairs_.Get<uint32_t>(), uint32_t(2), kWords);
        PipeBarrier<PIPE_V>();
    }

    template <bool Wide>
    __aicore__ inline void MapLocal(LocalTensor<int32_t> selected, uint32_t pages, uint32_t live)
    {
        if (!pairsReady_) {
            InitPairs();
            pairsReady_ = true;
        }
        // Scalar work scales with pages (at most 16), including for dense
        // tiles. Shift unsigned to preserve wraparound for arbitrary IDs.
        SyncSlots<HardEvent::MTE2_S>();
        SyncSlots<HardEvent::V_S>();
        const auto* p32 = reinterpret_cast<const __ubuf__ int32_t*>(ids_.Get<int32_t>().GetPhyAddr());
        const auto* p64 = reinterpret_cast<const __ubuf__ int64_t*>(ids_.Get<int64_t>().GetPhyAddr());
        auto* bases = reinterpret_cast<__ubuf__ uint64_t*>(bases_.Get<int64_t>().GetPhyAddr());
        for (uint32_t i = 0; i < pages; ++i) {
            const uint64_t page = Wide ? p64[i] : p32[i];
            bases[i] = page * kPageSize;
        }
        SyncSlots<HardEvent::S_V>();
        const uint32_t words = 2 * live;
        Gather(doubled_.Get<int32_t>(), selected, pairs_.Get<uint32_t>(), 0, words);
        PipeBarrier<PIPE_V>();
        // Bits [10:7] select one of 16 pages. Divide by 16 to convert
        // its row offset to an 8-byte table offset, then select low/high.
        And(lookup_.Get<uint16_t>(), doubled_.Get<uint16_t>(), pageMask_.Get<uint16_t>(), 2 * words);
        PipeBarrier<PIPE_V>();
        And(doubled_.Get<uint16_t>(), doubled_.Get<uint16_t>(), rowMask_.Get<uint16_t>(), 2 * words);
        ShiftRight(lookup_.Get<uint32_t>(), lookup_.Get<uint32_t>(), uint32_t(4), words);
        PipeBarrier<PIPE_V>();
        Add(lookup_.Get<int32_t>(), lookup_.Get<int32_t>(), wordOffsets_.Get<int32_t>(), words);
        PipeBarrier<PIPE_V>();
        Gather(physical_.Get<int32_t>(), bases_.Get<int32_t>(), lookup_.Get<uint32_t>(), 0, words);
        PipeBarrier<PIPE_V>();
        // Page bases have seven zero low bits. Adding [row % 128, 0]
        // cannot carry into the high word, even for negative page IDs.
        Add(physical_.Get<int32_t>(), physical_.Get<int32_t>(), doubled_.Get<int32_t>(), words);
    }

    GlobalTensor<int32_t> mask_, prefix_, pages32_, dest_;
    GlobalTensor<int8_t> binary_;
    GlobalTensor<int64_t> pages64_, local_;
    TBuf<TPosition::VECCALC> hits_, floats_, bits_, lanes_, positions_, packed_, physical_, ids_, bases_;
    TBuf<TPosition::VECCALC> pairs_, wordOffsets_, pageMask_, rowMask_, doubled_, lookup_;
    uint32_t rows_, rank_, capacity_;
    bool binaryTiles_, pairsReady_ = false;
};
}  // namespace

extern "C" __global__ __aicore__ void dcp8_slots(__gm__ void* mask, __gm__ void* prefix, __gm__ void* pages,
                                                 __gm__ void* local, __gm__ void* dest, uint32_t owners,
                                                 uint32_t rows, uint32_t rank, uint32_t capacity, uint32_t wide,
                                                 uint32_t tileRows)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    Dcp8Slots op;
    op.Init(pipe, mask, prefix, pages, local, dest, rows, rank, capacity, tileRows);
    if (wide) {
        op.Run<true>(owners);
    } else {
        op.Run<false>(owners);
    }
}

extern "C" void launch_dcp8_slots(void* stream, void* mask, void* prefix, void* pages, void* local, void* dest,
                                  uint32_t owners, uint32_t rows, uint32_t rank, uint32_t capacity,
                                  uint32_t wide, uint32_t aiv, uint32_t tileRows)
{
    const uint32_t tasks = owners * ((rows + kRows - 1) / kRows);
    const uint32_t blocks = tasks < aiv ? tasks : aiv;
    dcp8_slots<<<blocks, nullptr, stream>>>(mask, prefix, pages, local, dest, owners, rows, rank, capacity, wide,
                                           tileRows);
}
