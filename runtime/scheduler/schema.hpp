#pragma once
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <string_view>
#include <span>
#include <vector>

namespace ctx6 {
// Per-GEN, opt-in template proposals adapted from tools-1216/plan.cpp.
// Only the engine's caller can supply the compiled literals. A wrong suggestion
// is rejected by the usual target verifier. No chosen values or tool executions.
struct Schema {
    using Vec=std::vector<int32_t>;
    using Chain=std::vector<Vec>;
    std::vector<Chain> plans;
    Vec emitted;
    bool active=false,used=false;
    unsigned windows=0, proposed=0, retained=0;
    static constexpr int open=248058, close=248059, newline=198;
    bool load(std::string_view raw) {
        *this=Schema{};
        if (raw.empty() || raw.size()>65536 || raw.back()==',') return false;
        auto read=[&](int lo,int hi) {
            int val=-1;
            if (raw.empty()) return -1;
            const char *end=raw.data()+raw.size();
            auto r=std::from_chars(raw.data(),end,val);
            if (r.ec!=std::errc{} || val<lo || val>hi || (r.ptr!=end && *r.ptr!=',')) return -1;
            raw.remove_prefix(size_t(r.ptr-raw.data())+size_t(r.ptr!=end));
            return val;
        };
        int n=read(1,128);
        if(n<0) return false;
        std::vector<Chain> parsed(n);
        for(auto &chain:parsed) {
            int count=read(1,128);
            if(count<0) return false;
            chain.resize(count);
            for(auto &part:chain) {
                int k=read(1,512);
                if(k<0) return false;
                for(int j=0;j<k;++j) {
                    int t=read(0,248319);
                    if(t<0 || (t>=248044 && t!=close)) return false;
                    part.push_back(t);
                }
                if(part.front()!=newline) return false;
            }
            if(chain.back().back()!=close) return false;
        }
        if(!raw.empty()) return false;
        plans.swap(parsed);
        return true;
    }
    void append(int t) {
        if(plans.empty()) return;
        if(t==open) { active=true; emitted.clear(); return; }
        if(!active) return;
        if(t==close || emitted.size()>=2048) { active=false; return; }
        emitted.push_back(t);
    }
    // Simple, single-line values only. Stop at holes and on incompatible output.
    std::span<const int32_t> tail(const Chain &parts) const {
        size_t at=0;
        for (size_t i=0;i<parts.size();++i) {
            const Vec& part=parts[i];
            if(i) {
                while(at<emitted.size() && emitted[at]!=newline) ++at;
                if(at==emitted.size()) return {};
            }
            for(size_t j=0;j<part.size();++j) {
                if(at==emitted.size()) return {part.data()+j,std::min<size_t>(7,part.size()-j)};
                if(emitted[at++]!=part[j]) return {};
            }
        }
        return {};
    }
    int propose(int32_t *dst) {
        used=false;
        if(!active) return 0;
        std::span<const int32_t> common;
        for(const auto& chain:plans) {
            auto rest=tail(chain);
            if(rest.empty()) continue;
            if(common.empty()) common=rest;
            else {
                size_t n=0;
                while(n<common.size() && n<rest.size() && common[n]==rest[n]) ++n;
                if(n==0) return 0;
                common=common.first(n);
            }
        }
        if(common.empty()) return 0;
        std::copy(common.begin(),common.end(),dst);
        used=true;
        ++windows;
        proposed+=common.size();
        return int(common.size()+1);
    }
};
}
