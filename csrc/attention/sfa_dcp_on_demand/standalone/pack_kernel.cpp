// SPDX-License-Identifier: Apache-2.0
// Pack physical PA rows directly into [R * 512 main | R * 64 rope].
#include "kernel_operator.h"

using namespace AscendC;

namespace {
using Word = uint16_t;  // Preserve all BF16 bit patterns.
constexpr uint32_t kMain = 512;
constexpr uint32_t kRope = 64;
constexpr uint32_t kBatch = 64;
constexpr uint32_t kRopeStart = kBatch * kMain;
constexpr uint32_t kTile = 1024;

class Dcp8Pack {
public:
    __aicore__ inline void Init(TPipe& pipe, __gm__ void* main, __gm__ void* rope, __gm__ void* slots,
                               __gm__ void* wire, uint64_t mainPitch, uint64_t ropePitch, uint64_t rows,
                               uint32_t pageShift, uint32_t live, uint32_t capacity)
    {
        main_.SetGlobalBuffer((__gm__ Word*)main);
        rope_.SetGlobalBuffer((__gm__ Word*)rope);
        slots_.SetGlobalBuffer((__gm__ int64_t*)slots);
        wire_.SetGlobalBuffer((__gm__ Word*)wire);
        mainPitch_ = mainPitch;
        ropePitch_ = ropePitch;
        rows_ = rows;
        pageShift_ = pageShift;
        pageMask_ = (1U << pageShift) - 1;
        live_ = live;
        capacity_ = capacity;
        pipe.InitBuffer(indices_, kTile * sizeof(int64_t));
        pipe.InitBuffer(ping_, kBatch * (kMain + kRope) * sizeof(Word));
        pipe.InitBuffer(pong_, kBatch * (kMain + kRope) * sizeof(Word));
    }

    __aicore__ inline void Run(uint32_t tile)
    {
        LocalTensor<int64_t> slots = indices_.Get<int64_t>();
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        bool pong = false;
        for (uint32_t start = GetBlockIdx() * tile; start < capacity_; start += GetBlockNum() * tile) {
            const uint32_t count = capacity_ - start < tile ? capacity_ - start : tile;
            const uint32_t remaining = start < live_ ? live_ - start : 0;
            const uint32_t live = remaining < count ? remaining : count;
            if (live) {
                // All reads from the previous index tile precede its replacement.
                SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
                const DataCopyExtParams copy{1, static_cast<uint32_t>(live * sizeof(int64_t)), 0, 0, 0};
                const DataCopyPadExtParams<int64_t> pad{true, 0, 0, 0};
                DataCopyPad(slots, slots_[start], copy, pad);
                SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            }
            for (uint32_t i = 0; i < count; i += kBatch) {
                const uint32_t size = count - i < kBatch ? count - i : kBatch;
                const uint32_t left = i < live ? live - i : 0;
                const uint32_t n = left < size ? left : size;
                const event_t event = pong ? EVENT_ID1 : EVENT_ID0;
                LocalTensor<Word> payload = pong ? pong_.Get<Word>() : ping_.Get<Word>();
                pong = !pong;
                WaitFlag<HardEvent::MTE3_MTE2>(event);
                if (n) {
                    Load(payload, slots[i], n, event);
                }
                if (n < size) {
                    Zero(payload, n, size - n, event);
                }
                SetFlag<HardEvent::MTE2_MTE3>(event);
                WaitFlag<HardEvent::MTE2_MTE3>(event);
                const uint64_t row = start + i;
                DataCopy(wire_[row * kMain], payload, size * kMain);
                DataCopy(wire_[static_cast<uint64_t>(capacity_) * kMain + row * kRope],
                         payload[kRopeStart], size * kRope);
                SetFlag<HardEvent::MTE3_MTE2>(event);
            }
        }
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    }

private:
    __aicore__ inline void Zero(LocalTensor<Word> payload, uint32_t start, uint32_t n, event_t event)
    {
        // Serialize only padding or invalid slots with the MTE2 producer.
        // This also orders a prior use of this UB buffer by MTE3 before V.
        SetFlag<HardEvent::MTE2_V>(event);
        WaitFlag<HardEvent::MTE2_V>(event);
        Duplicate(payload[start * kMain], static_cast<Word>(0), n * kMain);
        Duplicate(payload[kRopeStart + start * kRope], static_cast<Word>(0), n * kRope);
        SetFlag<HardEvent::V_MTE2>(event);
        WaitFlag<HardEvent::V_MTE2>(event);
    }

    __aicore__ inline void CopyRows(LocalTensor<Word> payload, uint32_t start, uint64_t slot, uint32_t n)
    {
        const uint64_t page = slot >> pageShift_;
        const uint64_t offset = slot & pageMask_;
        DataCopy(payload[start * kMain], main_[page * mainPitch_ + offset * kMain], n * kMain);
        DataCopy(payload[kRopeStart + start * kRope], rope_[page * ropePitch_ + offset * kRope], n * kRope);
    }

    __aicore__ inline void Load(LocalTensor<Word> payload, LocalTensor<int64_t> slots, uint32_t n, event_t event)
    {
        // A combined Layerwise allocation can leave gaps after every page.
        // An entire batch can use two DMA reads only inside one physical page.
        const uint64_t first = static_cast<uint64_t>(slots.GetValue(0));
        if (first < rows_ && (first & pageMask_) + n <= pageMask_ + 1 &&
            static_cast<uint64_t>(slots.GetValue(n - 1)) == first + n - 1) {
            bool dense = true;
            for (uint32_t j = 1; j + 1 < n; ++j) {
                if (static_cast<uint64_t>(slots.GetValue(j)) != first + j) {
                    dense = false;
                    break;
                }
            }
            if (dense) {
                CopyRows(payload, 0, first, n);
                return;
            }
        }
        for (uint32_t j = 0; j < n; ++j) {
            const uint64_t slot = static_cast<uint64_t>(slots.GetValue(j));
            if (slot < rows_) {
                CopyRows(payload, j, slot, 1);
            } else {
                // Defensive bounds check for standalone callers. The planner
                // supplies only in-range physical slots in this prefix.
                Zero(payload, j, 1, event);
            }
        }
    }

    GlobalTensor<Word> main_, rope_, wire_;
    GlobalTensor<int64_t> slots_;
    TBuf<TPosition::VECCALC> indices_, ping_, pong_;
    uint64_t mainPitch_, ropePitch_, rows_;
    uint32_t pageShift_, pageMask_, live_, capacity_;
};
}  // namespace

extern "C" __global__ __aicore__ void dcp8_pack_bf16(__gm__ void* main, __gm__ void* rope, __gm__ void* slots,
                                                     __gm__ void* wire, uint64_t mainPitch, uint64_t ropePitch,
                                                     uint64_t rows, uint32_t pageShift, uint32_t live,
                                                     uint32_t capacity, uint32_t tile)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    Dcp8Pack op;
    op.Init(pipe, main, rope, slots, wire, mainPitch, ropePitch, rows, pageShift, live, capacity);
    op.Run(tile);
}

extern "C" void launch_dcp8_pack(void* stream, void* main, void* rope, void* slots, void* wire,
                                 uint64_t mainPitch, uint64_t ropePitch, uint64_t rows, uint32_t pageShift,
                                 uint32_t live, uint32_t capacity, uint32_t aiv)
{
    const uint32_t perCore = (capacity - 1) / aiv + 1;
    const uint32_t tile = perCore >= kTile ? kTile : (perCore + kBatch - 1) / kBatch * kBatch;
    const uint32_t tasks = (capacity - 1) / tile + 1;
    const uint32_t blocks = tasks < aiv ? tasks : aiv;
    dcp8_pack_bf16<<<blocks, nullptr, stream>>>(main, rope, slots, wire, mainPitch, ropePitch,
                                                rows, pageShift, live, capacity, tile);
}
