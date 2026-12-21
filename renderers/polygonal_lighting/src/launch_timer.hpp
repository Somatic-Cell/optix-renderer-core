#pragma once

#include <cuda_driver_wrapper/event.hpp>

#include <cstddef>
#include <optional>
#include <vector>

namespace renderer::polygonal_lighting::detail
{
// ストリームは 1 本．完了済みの組だけを投入順に回収し，表示のための同期は行わない．
class LaunchTimer
{
    struct Pair
    {
        cuda_driver_wrapper::Event begin, end;
        explicit Pair(CUcontext ctx) : begin(ctx, CU_EVENT_DEFAULT), end(ctx, CU_EVENT_DEFAULT) {}
    };

    std::vector<Pair> events_;
    std::size_t first_{}, pending_{};
    std::optional<float> last_;

public:
    LaunchTimer(CUcontext ctx, std::size_t slots)
    {
        events_.reserve(slots);
        for (std::size_t i = 0; i < slots; ++i) events_.emplace_back(ctx);
    }

    // 古い条件で投入した計測は破棄．同一ストリームでの再記録は最新の記録を参照する．
    void reset() noexcept
    {
        first_ = pending_ = 0;
        last_.reset();
    }

    [[nodiscard]] std::optional<float> last() const noexcept { return last_; }

    bool collect()
    {
        while (pending_)
        {
            const auto& pair = events_[first_];
            if (!is_event_ready(pair.end)) return false;
            last_ = elapsed_time_ms(pair.begin, pair.end);
            first_ = (first_ + 1) % events_.size();
            --pending_;
        }
        return true;
    }

    template<class Launch>
    void submit(const cuda_driver_wrapper::Stream& stream, Launch launch)
    {
        if (events_.empty()) return launch();
        // 出力スロットを取得した後なので，満杯なら最古の計測は必ず完了している．
        if (pending_ == events_.size()) collect();
        auto& pair = events_[(first_ + pending_) % events_.size()];
        record_event(pair.begin, stream);
        launch();
        record_event(pair.end, stream);
        ++pending_;
    }
};
} // namespace renderer::polygonal_lighting::detail