// SPDX-License-Identifier: Apache-2.0
// DCP8 V5d: each owner contributes [R*512 main | R*64 rope] BF16 words.
#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t kOwners = 8;
constexpr uint32_t kMain = 512;
constexpr uint32_t kRope = 64;
constexpr uint32_t kWidth = kMain + kRope;
constexpr uint32_t kTile = 1024;
constexpr uint32_t kBatch = 64;
constexpr uint32_t kRopeStart = kBatch * kMain;
using Word = uint16_t;  // Raw BF16 bits, including NaN payloads.

class Dcp8Scatter {
public:
    __aicore__ inline void Init(TPipe& pipe, __gm__ void* wire, __gm__ void* slots,
                               __gm__ void* main, __gm__ void* rope, uint32_t capacity, uint32_t rows)
    {
        capacity_ = capacity;
        rows_ = rows;
        wire_.SetGlobalBuffer((__gm__ Word*)wire);
        slots_.SetGlobalBuffer((__gm__ int32_t*)slots);
        main_.SetGlobalBuffer((__gm__ Word*)main);
        rope_.SetGlobalBuffer((__gm__ Word*)rope);
        pipe.InitBuffer(indices_, kTile * sizeof(int32_t));
        pipe.InitBuffer(ping_, kBatch * kWidth * sizeof(Word));
        pipe.InitBuffer(pong_, kBatch * kWidth * sizeof(Word));
    }

    __aicore__ inline void Run()
    {
        const uint32_t tiles = (capacity_ + kTile - 1) / kTile;
        LocalTensor<int32_t> dest = indices_.Get<int32_t>();
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        bool pong = false;
        for (uint32_t task = GetBlockIdx(); task < kOwners * tiles; task += GetBlockNum()) {
            const uint32_t owner = task / tiles;
            const uint32_t start = (task % tiles) * kTile;
            const uint32_t count = capacity_ - start < kTile ? capacity_ - start : kTile;
            const uint64_t base = static_cast<uint64_t>(owner) * capacity_;
            const DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(int32_t)), 0, 0, 0};
            const DataCopyPadExtParams<int32_t> pad{true, 0, 0, 0};
            // The one index buffer may be reused only after all scalar reads of the previous tile.
            SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
            DataCopyPad(dest, slots_[base + start], copy, pad);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

            const uint64_t mainStart = base * kWidth + static_cast<uint64_t>(start) * kMain;
            const uint64_t ropeStart = base * kWidth + static_cast<uint64_t>(capacity_) * kMain +
                                       static_cast<uint64_t>(start) * kRope;
            for (uint32_t i = 0; i < count; i += kBatch) {
                const uint32_t n = count - i < kBatch ? count - i : kBatch;
                const event_t event = pong ? EVENT_ID1 : EVENT_ID0;
                LocalTensor<Word> payload = pong ? pong_.Get<Word>() : ping_.Get<Word>();
                pong = !pong;
                WaitFlag<HardEvent::MTE3_MTE2>(event);
                DataCopy(payload, wire_[mainStart + static_cast<uint64_t>(i) * kMain], n * kMain);
                DataCopy(payload[kRopeStart], wire_[ropeStart + static_cast<uint64_t>(i) * kRope], n * kRope);
                SetFlag<HardEvent::MTE2_MTE3>(event);
                WaitFlag<HardEvent::MTE2_MTE3>(event);
                Store(dest[i], payload, n);
                SetFlag<HardEvent::MTE3_MTE2>(event);
            }
        }
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    }

private:
    __aicore__ inline void Store(LocalTensor<int32_t> dest, LocalTensor<Word> payload, uint32_t n)
    {
        const uint32_t first = static_cast<uint32_t>(dest.GetValue(0));
        // Check the endpoints before scanning. Even a damaged list with an
        // interior sentinel must never write the corresponding hole.
        if (first < rows_ && n <= rows_ - first &&
            static_cast<uint32_t>(dest.GetValue(n - 1)) == first + n - 1) {
            bool dense = true;
            for (uint32_t j = 1; j + 1 < n; ++j) {
                if (static_cast<uint32_t>(dest.GetValue(j)) != first + j) {
                    dense = false;
                    break;
                }
            }
            if (dense) {
                const uint64_t row = first;
                DataCopy(main_[row * kMain], payload, n * kMain);
                DataCopy(rope_[row * kRope], payload[kRopeStart], n * kRope);
                return;
            }
        }
        for (uint32_t j = 0; j < n; ++j) {
            // rows_ <= INT32_MAX. The unsigned check also rejects all negative indices.
            const uint32_t slot = static_cast<uint32_t>(dest.GetValue(j));
            if (slot < rows_) {
                const uint64_t row = slot;
                DataCopy(main_[row * kMain], payload[j * kMain], kMain);
                DataCopy(rope_[row * kRope], payload[kRopeStart + j * kRope], kRope);
            }
        }
    }

    GlobalTensor<Word> wire_, main_, rope_;
    GlobalTensor<int32_t> slots_;
    TBuf<TPosition::VECCALC> indices_, ping_, pong_;
    uint32_t capacity_, rows_;
};
}  // namespace

extern "C" __global__ __aicore__ void dcp8_restore_bf16(__gm__ void* wire, __gm__ void* slots,
                                                        __gm__ void* main, __gm__ void* rope,
                                                        uint32_t capacity, uint32_t rows)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    Dcp8Scatter op;
    op.Init(pipe, wire, slots, main, rope, capacity, rows);
    op.Run();
}

extern "C" void launch_dcp8_restore(void* stream, void* wire, void* slots, void* main, void* rope,
                                    uint32_t capacity, uint32_t rows, uint32_t aiv)
{
    const uint32_t tasks = kOwners * ((capacity + kTile - 1) / kTile);
    const uint32_t blocks = tasks < aiv ? tasks : aiv;
    dcp8_restore_bf16<<<blocks, nullptr, stream>>>(wire, slots, main, rope, capacity, rows);
}
